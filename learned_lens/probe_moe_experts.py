"""Measure numeric vocabulary signal in individual expert writes."""

import argparse
import json
from collections import Counter
from pathlib import Path

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

from baseline_entry.main import load_inputs, structured_with_fallback, visit_address
from collect_paired import MODEL_ID, save_cache
from collect_visit_rankings import batch_inputs
from paired_tasks import encode_aliases
from train_paired import output_tokens

VISITS = (12, 24, 34, 35, 36, 43, 44, 45, 46, 47)


def collect(model, batches, addresses, number_ids):
    output = []
    with model.session(remote=True):
        for ids, positions in batches:
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                llm = model.model.language_model
                visits = []
                for layer, repeat in addresses:
                    for _ in tracer.iter[repeat]:
                        experts = llm.layers[layer].mlp.experts
                        features, selected, weights = experts.inputs[0][:3]
                        index = torch.arange(len(ids), device="cpu") * ids.shape[1] + positions.cpu()
                        routing = weights[index].argsort(dim=-1, descending=True)
                        expert_ids = selected[index].gather(-1, routing).reshape(-1, 1)
                        count = routing.shape[-1]
                        x = features[index].repeat_interleave(count, dim=0)
                        strength = torch.ones_like(weights[index]).reshape(-1, 1)
                        writes = experts(x, expert_ids, strength).reshape(len(ids), count, -1)
                        logits = model.lm_head(llm.norm(writes)).float()
                        native = logits.topk(32).indices
                        vocab = number_ids.to(logits.device)
                        numeric = vocab[logits[..., vocab].topk(32).indices]
                        visits.append(torch.stack((native, numeric), dim=2).to("cpu", torch.int32))
                output.append(torch.stack(visits, dim=1))
        nnsight.save(output)
    return torch.cat(output)


def summarize(rows, ranks, tokenizer):
    for channel, name in enumerate(("all-vocabulary", "numbers-only diagnostic")):
        candidates = output_tokens(tokenizer, ranks[..., channel, :].flatten(1, 2), 10)
        wins, losses = Counter(), Counter()
        for row, readouts in zip(rows, candidates, strict=True):
            options = set(row["options"])
            gold = row["intermediate"]
            for choice, strings in enumerate(readouts):
                vote = next((token.strip() for token in strings if token.strip() in options), None)
                wins[choice] += vote == gold
                losses[choice] += vote is not None and vote != gold
        count = ranks.shape[2]
        order = sorted(range(len(VISITS) * count), key=lambda i: (wins[i] - losses[i], wins[i]), reverse=True)
        print(name, flush=True)
        for choice in order[:8]:
            visit, expert = divmod(choice, count)
            print(f"  Visit {VISITS[visit]}, routing rank {expert + 1}: "
                  f"{wins[choice]}/{len(rows)} correct, {losses[choice]} wrong", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("datasets", type=Path, nargs="+")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    items, rows = [], []
    for dataset in args.datasets:
        root = dataset.name
        positions = load_inputs(tokenizer, dataset / "questions.jsonl", structured_with_fallback)
        truth = {row["id"]: row for row in map(json.loads, (dataset / "truth.jsonl").read_text().splitlines())}
        for item, ids, position in positions:
            row = truth[item]
            if "arithmetic" in row["family"]:
                items.append((f"{root}/{item}", ids, position))
                rows.append(row)
    if not items:
        raise ValueError("No arithmetic examples in the provided datasets")
    model = TransformersModel(MODEL_ID)
    addresses = [visit_address(model.config.text_config, v) for v in VISITS]
    batches, order = batch_inputs(items)
    ids = torch.tensor(sorted({token for n in range(1, 100) for token in encode_aliases(tokenizer, str(n))}))
    print(f"NDIF expert probe on {len(items)} arithmetic questions in {len(batches)} forwards", flush=True)
    ranks = collect(model, batches, addresses, ids)[order]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_cache(torch, args.output, {"ids": [i for i, _, _ in items], "visits": list(VISITS), "ranks": ranks})
    summarize(rows, ranks, tokenizer)


if __name__ == "__main__":
    main()
