"""Capture native and isolated-head rankings with attention strength at visit 47."""

import argparse
import json
from pathlib import Path

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

from baseline_entry.main import question_boundary, structured_with_fallback, token_position, visit_address
from collect_paired import MODEL_ID, save_cache
from collect_visit_rankings import batch_inputs
from probe_attention_heads import ENSEMBLE_HEADS


def collect(model, batches, address, head_count, head_width):
    records = []
    layer, repeat = address
    with model.session(remote=True):
        for ids, positions in batches:
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                llm = model.model.language_model
                current = llm.layers[layer]
                for _ in tracer.iter[repeat]:
                    projection = current.self_attn.o_proj.linear
                    write = projection.input
                    rows = torch.arange(len(ids), device="cpu")
                    heads = write[rows, positions.cpu()].reshape(-1, head_count, head_width)
                    norm = heads.float().square().sum(-1).sqrt()
                    relative = norm / norm.median(-1, keepdim=True).values.clamp_min(1e-5)
                    selected = torch.tensor(ENSEMBLE_HEADS, device=heads.device)
                    all_heads = torch.arange(head_count, device=heads.device)
                    mask = (selected[:, None] == all_heads[None]).to(heads.dtype)
                    writes = projection((heads.unsqueeze(1) * mask[None, :, :, None]).flatten(-2))
                    attention = model.lm_head(llm.norm(writes)).float().topk(32).indices
                    state = current.post_attention_layernorm.input[rows, positions.cpu()]
                    logits = model.lm_head(llm.norm(state)).float()
                    native = logits.topk(32).indices
                    native_confidence = logits.max(-1).values - logits.logsumexp(-1)
                    features = torch.cat((norm[:, selected].log1p().cpu(),
                                          relative[:, selected].log1p().cpu(), native_confidence[:, None].cpu()), dim=1)
                    records.append((native.cpu().int(), attention.cpu().int(), features))
        nnsight.save(records)
    return tuple(torch.cat(fields) for fields in zip(*records, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lexical", type=Path)
    parser.add_argument("split", choices=("dev", "transfer"))
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    lexical = torch.load(args.lexical / f"{args.split}-0000.pt", weights_only=True)["rows"]
    benchmark = list(map(json.loads, (args.benchmark / "truth.jsonl").read_text().splitlines()))
    benchmark = [row for row in benchmark if row["family"] in ("lookup", "geography")]
    rows = lexical + benchmark
    items = []
    for row in rows:
        prompt = row["model_input"]
        encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded["input_ids"]
        boundary = structured_with_fallback(prompt) if "read_position" in row else question_boundary(prompt)
        position = token_position(encoded["offset_mapping"], boundary, row.get("read_position", len(ids) - 1))
        items.append((row["id"], torch.tensor([ids]), position))
    batches, order = batch_inputs(items)
    model = TransformersModel(MODEL_ID)
    conf = model.config.text_config
    print(f"Calibrating visit 47 on {len(rows)} lexical and original questions in {len(batches)} forwards", flush=True)
    native, attention, features = collect(model, batches, visit_address(conf, 47),
                                           conf.num_attention_heads, conf.head_dim)
    if len(native) != len(items):
        raise ValueError("NDIF returned an incomplete calibration")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_cache(torch, args.output, {"rows": rows, "native": native[order], "attention": attention[order],
                                    "features": features[order]})
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
