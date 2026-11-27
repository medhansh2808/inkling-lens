"""Compare numeric readouts at fixed punctuation and chat boundaries on NDIF."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

from collect_paired import MODEL_ID, save_cache
from train_paired import evaluate

POLICIES = ("structured", "provided", "content-end", "before-question", "no-fallback")


def positions_for(row, tokenizer, token_position, structured, no_fallback):
    text = row["model_input"]
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    fallback = row["read_position"]
    if tokenizer.decode([ids[fallback]]) != row["read_token"]:
        raise ValueError(f"Unexpected token at the provided boundary for {row['id']}")
    question = text.rfind("?")
    marker = token_position(offsets, question, fallback)
    preceding = max(marker - 1, 0) if question >= 0 else fallback
    end = len(text.removesuffix("<|end_message|><|message_model|>").rstrip()) - 1
    content = token_position(offsets, end, fallback)
    preferred = token_position(offsets, structured(text), fallback)
    punctuation = token_position(offsets, no_fallback(text), fallback)
    return ids, (preferred, fallback, content, preceding, punctuation)


def collect(model, batches, addresses, decoder):
    numeric, artifact, cutoff, temperature, method = decoder
    results = []
    with model.session(remote=True):
        for tokens, positions in batches:
            with model.trace({"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}) as tracer:
                llm = model.model.language_model
                ranking = []
                for visit, (layer, run) in enumerate(addresses):
                    for _ in tracer.iter[run]:
                        all_states = llm.layers[layer].post_attention_layernorm.input
                        examples = torch.arange(len(tokens), device="cpu")[:, None]
                        hidden = llm.norm(all_states[examples, positions.cpu()])
                        scores = model.lm_head(hidden).float()
                        channels = []
                        for x, logits in zip(hidden.flatten(0, 1), scores.flatten(0, 1), strict=True):
                            channels.append(numeric.rank(logits, x, visit, artifact, cutoff, temperature, method, 64))
                        ranking.append(torch.stack(channels).reshape(len(tokens), positions.shape[-1], 64).cpu())
                results.append(torch.stack(ranking, dim=1))
        nnsight.save(results)
    return torch.cat(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--challenge", required=True, type=Path)
    parser.add_argument("--dataset", type=Path, action="append", required=True)
    parser.add_argument("--family", action="append")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().with_name("baseline_entry")))
    from main import VISITS, load_numeric, structured_boundary, structured_with_fallback, token_position, visit_address

    sys.path.insert(0, str(args.challenge.resolve() / "final-evals"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    args.work.mkdir(parents=True, exist_ok=True)
    model = TransformersModel(MODEL_ID)
    addresses = [visit_address(model.config.text_config, visit) for visit in VISITS]
    decoder = load_numeric(args.artifact)
    if decoder[1] is None:
        raise ValueError(f"Missing numeric decoder: {args.artifact}")

    rows = []
    for dataset in args.dataset:
        for line in (dataset / "truth.jsonl").read_text().splitlines():
            row = json.loads(line)
            if args.family and row["family"] not in args.family:
                continue
            row["id"] = f"{dataset.parent.name}-{row['id']}"
            rows.append(row)
    if not rows:
        raise ValueError("No matched prompts in the requested families")
    buckets = defaultdict(list)
    for index, row in enumerate(rows):
        ids, offsets = positions_for(row, tokenizer, token_position, structured_with_fallback, structured_boundary)
        buckets[len(ids)].append((index, ids, offsets))
    batches, indices = [], []
    for bucket in buckets.values():
        for start in range(0, len(bucket), 6):
            index, ids, positions = zip(*bucket[start:start + 6], strict=True)
            indices.extend(index)
            batches.append((torch.tensor(ids), torch.tensor(positions)))
    print(f"NDIF boundary comparison on {len(rows)} prompts in {len(batches)} forwards", flush=True)
    ranks = collect(model, batches, addresses, decoder)[torch.tensor(indices).argsort()]
    save_cache(torch, args.work / "readouts.pt", {"rows": rows, "policies": list(POLICIES), "ranks": ranks})
    for index, name in enumerate(POLICIES):
        evaluate(name, "dev", rows, ranks[:, :, index], VISITS, tokenizer, args.work)


if __name__ == "__main__":
    main()
