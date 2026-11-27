"""Find lookup signal in individual gated attention writes at the selected token."""

import argparse
from collections import Counter
from pathlib import Path

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

from baseline_entry.attention import fuse
from baseline_entry.main import visit_address
from collect_numeric import pack
from collect_paired import MODEL_ID, save_cache
from train_paired import output_tokens

VISITS = (24, 36, 43, 44, 45, 46, 47)
ENSEMBLE_HEADS = (18, 0, 8)
ENSEMBLE_WEIGHTS = (1.0, 0.5, 1.0)
ENSEMBLE_OFFSET = 5


def read_heads(model, batches, addresses, heads, width, selected):
    outputs = []
    with model.session(remote=True):
        for ids, positions in batches:
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                language = model.model.language_model
                visits = []
                for index, repeat in addresses:
                    for _ in tracer.iter[repeat]:
                        projection = language.layers[index].self_attn.o_proj.linear
                        gated = projection.input
                        rows = torch.arange(gated.shape[0], device="cpu")
                        activation = gated[rows, positions.cpu()].reshape(-1, heads, width)
                        all_heads = torch.arange(heads, device=activation.device)
                        choices = torch.tensor(selected, device=activation.device)
                        mask = (choices[:, None] == all_heads[None]).to(activation.dtype)
                        isolated = activation.unsqueeze(1) * mask[None, :, :, None]
                        writes = projection(isolated.flatten(-2))
                        logits = model.lm_head(language.norm(writes))
                        visits.append(logits.float().topk(32).indices.to("cpu", torch.int32))
                outputs.append(torch.stack(visits, dim=1))
        nnsight.save(outputs)
    return torch.cat(outputs)


def summarize(rows, ranks, vocab, visits, selected):
    tokens = output_tokens(vocab, ranks.flatten(1, 2), 10)
    wins, losses, gold_hits = Counter(), Counter(), Counter()
    for row, outputs in zip(rows, tokens, strict=True):
        gold = row["intermediate"].strip().lower()
        options = {word.strip().lower() for word in row["options"]}
        for readout, ranked in enumerate(outputs):
            lowered = [value.strip().lower() for value in ranked]
            vote = next((value for value in lowered if value in options), None)
            wins[readout] += vote == gold
            losses[readout] += vote is not None and vote != gold
            gold_hits[readout] += gold in lowered
    choices = sorted(range(ranks.shape[1] * ranks.shape[2]),
                     key=lambda i: (wins[i] - losses[i], wins[i], gold_hits[i]), reverse=True)
    for pick in choices[:12]:
        visit, head = divmod(pick, ranks.shape[2])
        print(f"Visit {visits[visit]} head {selected[head]}: {wins[pick]} correct, {losses[pick]} wrong, "
              f"{gold_hits[pick]}/{len(rows)} surface the target", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--split", choices=("dev", "transfer"), default="dev")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pick", nargs=2, metavar=("VISIT", "HEAD"), type=int)
    mode.add_argument("--ensemble", action="store_true")
    args = parser.parse_args()
    data = torch.load(args.work / f"{args.split}-0000.pt", weights_only=True)
    rows = data["rows"]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = TransformersModel(MODEL_ID)
    config = model.config.text_config
    heads, width = config.num_attention_heads, config.head_dim
    if (heads, width) != (config.swa_num_attention_heads, config.swa_head_dim):
        raise ValueError("Attention shapes differ between layer types")
    visits = VISITS
    selected = tuple(range(heads))
    if args.pick:
        visit, head = args.pick
        if visit not in VISITS or not 0 <= head < heads:
            parser.error("Invalid visit or attention head")
        visits, selected = (visit,), (head,)
    elif args.ensemble:
        visits, selected = (47,), ENSEMBLE_HEADS
    addresses = [visit_address(config, v) for v in visits]
    batches, order = pack(tokenizer, rows)
    print(f"NDIF attention probe on {len(rows)} lookup questions across {len(addresses)} visits", flush=True)
    ranks = read_heads(model, batches, addresses, heads, width, selected)[order]
    if ranks.shape != (len(rows), len(visits), len(selected), 32):
        raise ValueError(f"Unexpected ranking shape {tuple(ranks.shape)}")
    suffix = f"-{visits[0]}-{selected[0]}" if args.pick else "-ensemble" if args.ensemble else ""
    save_cache(torch, args.work / f"attention-{args.split}{suffix}.pt",
               {"ids": [row["id"] for row in rows], "visits": list(visits),
                "heads": list(selected), "ranks": ranks})
    if args.ensemble:
        fused = torch.stack([fuse(example[0], ENSEMBLE_WEIGHTS, ENSEMBLE_OFFSET, 32)
                             for example in ranks])
        summarize(rows, fused[:, None, None, :], tokenizer, visits, ("ensemble",))
        summarize(rows, ranks[:, :, :1], tokenizer, visits, selected[:1])
    else:
        summarize(rows, ranks, tokenizer, visits, selected)


if __name__ == "__main__":
    main()
