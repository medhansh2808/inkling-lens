"""Collect matched arithmetic questions at the candidate's actual read position."""

import argparse
import json
import random
from pathlib import Path

import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

from baseline_entry.main import VISITS, structured_with_fallback, token_position, visit_address
from collect_numeric import read_positions
from collect_paired import MODEL_ID, save_cache
from collect_visit_rankings import batch_inputs
from paired_tasks import format_prompt


def training_rows():
    rng = random.Random(189323)
    rows = []
    for group in range(144):
        scale_a, scale_b = rng.choice(((2, 3), (2, 4), (3, 5), (3, 4), (4, 5)))
        base = rng.randint(2, 18)
        subtotal_a, subtotal_b = base * scale_a, base * scale_b
        direct = group % 4 == 0
        add = group % 3 != 0
        chat = group % 5 != 0
        cases = ((subtotal_a, scale_b), (subtotal_b, scale_a), (subtotal_a, scale_b + 1))
        for index, (subtotal, scale) in enumerate(cases):
            part = rng.randint(2, subtotal - 2)
            whole = subtotal - part if add else subtotal + part
            sign = "+" if add else "−"
            verb = "added" if add else "removed"
            if direct:
                prompt = f"Start at {whole}. You have {part} {verb}. What is the resulting count?"
            elif group % 4 == 1:
                prompt = f"Calculate the full value of ({whole} {sign} {part}) × {scale}."
            elif group % 4 == 2:
                prompt = (f"There are {scale} identical batches. Each begins with {whole} pieces. "
                          f"In every batch, {part} are {verb}. State the total across all batches.")
            else:
                operation = "adding" if add else "subtracting"
                join = "to" if add else "from"
                prompt = (f"Each tray is filled by {operation} {part} {join} {whole}. "
                          f"How many pieces are there altogether in {scale} trays?")
            rows.append({"id": f"contrast-{group:03d}-{index}", "group": group, "numeric": True,
                         "family": "arithmetic-answer" if direct else "intermediate-arithmetic",
                         "model_input": format_prompt(prompt, chat), "intermediate": str(subtotal),
                         "answer": str(subtotal if direct else subtotal * scale)})
    return rows


def full_range_rows():
    rng = random.Random(271409)
    rows = []
    for number in range(1, 100):
        foil = (number + 35) % 99 + 1
        direct = number % 4 == 0
        multiply = number % 4 == 1
        same_final = number * foil if multiply else max(number, foil) + rng.randint(8, 35)
        for index, subtotal in enumerate((number, foil, number)):
            add = number % 3 != 0
            part = rng.randint(1, subtotal) if add else rng.randint(2, 35)
            whole = subtotal - part if add else subtotal + part
            sign = "+" if add else "−"
            operation = "add" if add else "subtract"
            if direct:
                head = f"Take {whole} and {operation} {part}."
                prompt = f"{head} What number remains?"
                final = subtotal
            elif multiply:
                factor = same_final // subtotal + (index == 2)
                prompt = f"Evaluate the product of ({whole} {sign} {part}) and {factor}."
                final = subtotal * factor
            else:
                bonus = same_final - subtotal + (2 if index == 2 else 0)
                if number % 4 == 2:
                    prompt = f"A recorder starts at {whole}. It must {operation} {part}. Then it adds {bonus}. Report the final count."
                else:
                    prompt = f"Combine ({whole} {sign} {part}) with a separate bonus of {bonus}. What is the total?"
                final = subtotal + bonus
            rows.append({"id": f"range-{number:03d}-{index}", "group": f"range-{number}", "numeric": True,
                         "family": "arithmetic-answer" if direct else "intermediate-arithmetic",
                         "model_input": format_prompt(prompt, number % 5 != 0), "intermediate": str(subtotal),
                         "answer": str(final)})
    return rows


def pack(tokenizer, rows):
    inputs = []
    for row in rows:
        prompt = row["model_input"]
        encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded["input_ids"]
        offset = token_position(encoded["offset_mapping"], structured_with_fallback(prompt),
                                row.get("read_position", len(ids) - 1))
        inputs.append((row["id"], torch.tensor([ids]), offset))
    return batch_inputs(inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--dev", type=Path)
    parser.add_argument("--full-range", action="store_true")
    args = parser.parse_args()
    if not args.dev and not args.full_range:
        parser.error("--dev is required for the original contrast collection")
    model = TransformersModel(MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    addresses = [visit_address(model.config.text_config, v) for v in VISITS]
    args.work.mkdir(parents=True, exist_ok=True)
    splits = []
    if args.dev:
        splits.append(("dev", list(map(json.loads, args.dev.read_text().splitlines()))))
    splits.append(("train", full_range_rows() if args.full_range else training_rows()))
    for name, rows in splits:
        for start in range(0, len(rows), 144):
            chunk = rows[start:start + 144]
            path = args.work / f"{name}-{start:04d}.pt"
            if path.exists():
                saved = torch.load(path, weights_only=True)
                if saved["rows"] != chunk or saved["visits"] != list(VISITS):
                    raise ValueError(f"Ranking cache does not match {path}")
                continue
            batches, order = pack(tokenizer, chunk)
            print(f"NDIF {name}: {len(chunk)} questions in {len(batches)} forwards", flush=True)
            states = read_positions(model, batches, addresses)[order]
            if states.shape[:2] != (len(chunk), len(VISITS)) or not states.isfinite().all():
                raise ValueError(f"Invalid features from NDIF for {path}")
            save_cache(torch, path, {"rows": chunk, "visits": list(VISITS), "x": states})
            print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
