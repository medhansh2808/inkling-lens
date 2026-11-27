"""Compare the same synthetic expression before a continuation and a question boundary."""

import argparse
import random
from pathlib import Path

import torch
from nnsight import TransformersModel
from safetensors.torch import load_file
from transformers import AutoTokenizer

from baseline_entry.main import VISITS, token_position, visit_address
from collect_numeric import read_positions
from collect_paired import MODEL_ID, save_cache
from collect_visit_rankings import batch_inputs
from paired_tasks import encode_aliases, format_prompt


def cases(split):
    rng = random.Random({"train": 97543, "transfer": 174963}[split])
    terms = list(range(4, 100))
    rng.shuffle(terms)
    if split == "transfer":
        terms = terms[:72]
    rows = []
    for i, target in enumerate(terms):
        part = rng.randint(2, target - 1)
        add = i % 3 != 0
        left = target - part if add else target + part + (0 if split == "train" else 40)
        if not add and split == "transfer":
            part += 40
        op = "+" if add else "−"
        prefix = (f"What is ({left} {op} {part})" if split == "train"
                  else f"Evaluate ({left} {op} {part})")
        factor = rng.randint(2, 6)
        complete = f"{prefix} times {factor}? Return the final value."
        focused = f"{prefix}?"
        options = [target, *rng.sample([v for v in range(1, 100) if v != target], 4)]
        rows.append({"id": f"transition-{split}-{i:03d}", "value": target, "options": options,
                     "source": format_prompt(complete, i % 5 != 0),
                     "focused": format_prompt(focused, i % 5 != 0)})
    return rows


def inputs(rows, tokenizer, view):
    examples = []
    for row in rows:
        text = row[view]
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded["input_ids"]
        boundary = text.rfind(")" if view == "source" else "?")
        position = token_position(encoded["offset_mapping"], boundary, -1)
        if position < 0:
            raise ValueError(f"Missing synthetic boundary for {row['id']}")
        examples.append((row["id"], torch.tensor([ids]), position))
    return batch_inputs(examples)


def ranks(states, weights):
    return (states.float() @ weights.T).argsort(dim=-1, descending=True) + 1


def summarize(units, rows, name):
    best_top, best_ballot = 0, 0
    for visit, ranking in zip(VISITS, units.transpose(0, 1).tolist(), strict=True):
        first = sum(order[0] == row["value"] for row, order in zip(rows, ranking, strict=True))
        vote = sum(next((value for value in order[:10] if value in row["options"]), None) == row["value"]
                   for row, order in zip(rows, ranking, strict=True))
        best_top, best_ballot = max(best_top, first), max(best_ballot, vote)
        print(f"{name}, visit {visit}: first number {first}/{len(rows)}, option ballot {vote}/{len(rows)}", flush=True)
    print(f"{name} best: first number {best_top}/{len(rows)}, option ballot {best_ballot}/{len(rows)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--challenge", required=True, type=Path)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = TransformersModel(MODEL_ID)
    addresses = [visit_address(model.config.text_config, visit) for visit in VISITS]
    number_ids = [encode_aliases(tokenizer, str(value))[0] for value in range(1, 100)]
    head = load_file(args.challenge / ".leaderboard/learned/head.safetensors")["weight"][number_ids].float()
    args.work.mkdir(parents=True, exist_ok=True)
    for split in ("train", "transfer"):
        rows = cases(split)
        for view in ("source", "focused"):
            path = args.work / f"{split}-{view}.pt"
            if path.exists():
                cached = torch.load(path, weights_only=True)
                if cached["rows"] != rows or cached["visits"] != list(VISITS):
                    raise ValueError(f"Unexpected cache for {path}")
                states = cached["states"]
            else:
                batches, order = inputs(rows, tokenizer, view)
                print(f"NDIF {split} {view}: {len(rows)} expressions in {len(batches)} forwards", flush=True)
                states = read_positions(model, batches, addresses)[order]
                save_cache(torch, path, {"visits": list(VISITS), "rows": rows, "states": states})
            summarize(ranks(states, head), rows, f"{split} {view}")


if __name__ == "__main__":
    main()
