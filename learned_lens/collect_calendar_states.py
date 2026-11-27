"""Build calendar training and transfer activations using fixed punctuation boundaries."""

import argparse
import random
from pathlib import Path

import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

from baseline_entry.main import VISITS, structured_boundary, token_position, visit_address
from collect_numeric import read_positions
from collect_paired import MODEL_ID, save_cache
from collect_visit_rankings import batch_inputs
from make_reference_set import DAYS, MONTHS
from paired_tasks import format_prompt


def prompts(start, distance, unit, direction, fold, index):
    if fold == "train":
        variants = (f"The reference point is {start}. What comes {distance} {unit} {direction} it?",
                    f"Begin at {start}. Move {distance} {unit} {direction} that reference. Name the resulting entry.",
                    f"Name the calendar entry {distance} {unit} {direction} {start}.")
    elif fold == "dev":
        variants = (f"A timeline begins on {start}. Which entry is positioned {distance} {unit} {direction} the beginning?",
                    f"Anchor the schedule at {start}. Shift by {distance} {unit} {direction} the anchor. Give the destination name.")
    else:
        variants = (f"At {start}, the time marker is set. If it moves {distance} {unit} {direction}, where does it land?",
                    f"The board highlights {start}. Look {distance} {unit} {direction} the highlight. State the name shown there.")
    return variants[index % len(variants)]


def examples(split):
    rng = random.Random({"train": 613507, "dev": 18347, "transfer": 82151}[split])
    combinations = [(cycle, begin, step)
                    for cycle in (DAYS, MONTHS)
                    for begin in range(len(cycle))
                    for step in range(1 - len(cycle), len(cycle))
                    if step]
    rng.shuffle(combinations)
    total = len(combinations) if split == "train" else 80
    rows = []
    for i, (cycle, begin, step) in enumerate(combinations[:total]):
        target = cycle[(begin + step) % len(cycle)]
        unit = "days" if cycle is DAYS else "months"
        text = prompts(cycle[begin], abs(step), unit, "before" if step < 0 else "after", split, i)
        options = [target, *rng.sample([value for value in cycle if value != target], 4)]
        rng.shuffle(options)
        rows.append({"id": f"cal-{split}-{i:04d}", "family": "calendar",
                     "intermediate": target, "options": options,
                     "model_input": format_prompt(text, i % 5 != 0)})
    return rows


def pack(rows, tokenizer):
    inputs = []
    for row in rows:
        text = row["model_input"]
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        tokens = encoded["input_ids"]
        position = token_position(encoded["offset_mapping"], structured_boundary(text), len(tokens) - 1)
        inputs.append((row["id"], torch.tensor([tokens]), position))
    return batch_inputs(inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = TransformersModel(MODEL_ID)
    addresses = [visit_address(model.config.text_config, v) for v in VISITS]
    for split in ("train", "dev", "transfer"):
        rows = examples(split)
        for start in range(0, len(rows), 144):
            current = rows[start:start + 144]
            path = args.work / f"{split}-{start:04d}.pt"
            if path.exists():
                cache = torch.load(path, weights_only=True)
                if cache["rows"] != current or cache["visits"] != list(VISITS):
                    raise ValueError(f"Cache does not match {path}")
                continue
            batches, order = pack(current, tokenizer)
            print(f"NDIF {split}: {len(current)} calendar prompts in {len(batches)} forwards", flush=True)
            states = read_positions(model, batches, addresses)[order]
            if states.shape[:2] != (len(current), len(VISITS)) or not torch.isfinite(states).all():
                raise ValueError(f"Incorrect calendar activation tensor for {path}")
            save_cache(torch, path, {"rows": current, "visits": list(VISITS), "x": states})
            print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
