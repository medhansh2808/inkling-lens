"""Collect punctuation-position states for an activation-only numeric readout."""

import argparse
import json
import random
from pathlib import Path

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

from collect_paired import MODEL_ID, save_cache
from entry.lenses import visit_address
from make_reference_set import DAYS, MONTHS
from paired_tasks import FACTS, format_prompt, make_tasks
from reference_lenses import VISITS, question_position


def training_rows(tokenizer):
    rng = random.Random(10779)
    rows = []
    for answer in range(1, 100):
        for i in range(3):
            b = rng.randrange(11, 45)
            if i == 0:
                prompt = f"What number do you get by subtracting {b} from {answer + b}? Give only the number."
            elif i == 1:
                prompt = f"How many remain after removing {b} items from a pile of {answer + b}?"
            else:
                factor = rng.randrange(2, 10)
                prompt = f"Divide {answer * factor} evenly into {factor} parts. How many are in each part?"
            rows.append({"id": f"numeric-{answer}-{i}", "model_input": format_prompt(prompt, True),
                         "intermediate": str(answer), "numeric": True})
    for row in make_tasks(tokenizer, "train", 20, seed=75501):
        rows.append({**row, "id": f"composition-{row['id']}", "numeric": row["family"] == "arithmetic"})
    for fact in FACTS["train"] + FACTS["dev"] + FACTS["transfer"]:
        city, country = fact.split(":")
        prompt = f"Name the country that has {city} as its capital. Which country is it?"
        rows.append({"id": f"country-{city}", "model_input": format_prompt(prompt, True),
                     "intermediate": country, "numeric": False})
    for cycle in (DAYS, MONTHS):
        for i, now in enumerate(cycle):
            unit = "day" if cycle is DAYS else "month"
            prompt = f"If it were {now}, what would the next {unit} be called?"
            rows.append({"id": f"calendar-{now}", "model_input": format_prompt(prompt, True),
                         "intermediate": cycle[(i + 1) % len(cycle)], "numeric": False})
    rng.shuffle(rows)
    return rows


def symbolic_rows(tokenizer):
    rng = random.Random(19837)
    rows = []
    for answer in range(1, 100):
        addends = [a for a in range(answer) if not (11 <= a <= 30 and 2 <= answer - a <= 9)]
        a = rng.choice(addends)
        b = rng.randint(10, 35)
        prompts = (
            f"Calculate {a} + {answer - a}. What is the result?",
            f"What is {answer + b} - {b}? Give just the result.",
            f"What is ({a} + {answer - a}) × {rng.randint(2, 7)}? Give the final result.",
        )
        for i, prompt in enumerate(prompts):
            rows.append({"id": f"symbolic-{answer}-{i}", "model_input": format_prompt(prompt, True),
                         "intermediate": str(answer), "numeric": True})
    for row in make_tasks(tokenizer, "train", 12, seed=28997):
        if row["family"] != "arithmetic":
            rows.append({**row, "id": f"symbolic-control-{row['id']}", "numeric": False})
    for cycle in (DAYS, MONTHS):
        for i, term in enumerate(cycle):
            prompt = f"What name is immediately before {term} in the usual calendar order?"
            rows.append({"id": f"symbolic-calendar-{i}-{len(cycle)}", "model_input": format_prompt(prompt, True),
                         "intermediate": cycle[(i - 1) % len(cycle)], "numeric": False})
    rng.shuffle(rows)
    return rows


def read_positions(model, batches, addresses):
    states = []
    with model.session(remote=True):
        for tokens, positions in batches:
            with model.trace({"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}) as tracer:
                llm = model.model.language_model
                visits = []
                for layer, run in addresses:
                    for _ in tracer.iter[run]:
                        h = llm.layers[layer].post_attention_layernorm.input
                        rows = torch.arange(h.shape[0], device=h.device)
                        state = h[rows, positions.to(h.device)]
                        visits.append(llm.norm(state).to("cpu", torch.float16))
                states.append(torch.stack(visits, dim=1))
        nnsight.save(states)
    return torch.cat(states)


def pack(tokenizer, rows):
    by_length = {}
    for i, row in enumerate(rows):
        text = row["model_input"]
        ids = tokenizer.encode(text, add_special_tokens=False)
        position = question_position(tokenizer, text, row.get("read_position", len(ids) - 1))
        by_length.setdefault(len(ids), []).append((i, ids, position))
    batches, indices = [], []
    for group in by_length.values():
        for start in range(0, len(group), 8):
            order, ids, positions = zip(*group[start:start + 8], strict=True)
            batches.append((torch.tensor(ids), torch.tensor(positions)))
            indices.extend(order)
    return batches, torch.tensor(indices).argsort()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--dev", type=Path)
    parser.add_argument("--batch", type=int, default=180)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--symbolic", action="store_true")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("batch must be positive")
    if args.symbolic and (args.dev or args.eval_only):
        parser.error("--symbolic collects only the supplementary training corpus")
    if not args.symbolic and not args.dev:
        parser.error("--dev is required outside the supplementary training collection")
    args.work.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = TransformersModel(MODEL_ID)
    addresses = [visit_address(model.config.text_config, visit) for visit in VISITS]
    if args.symbolic:
        splits = [("train", symbolic_rows(tokenizer))]
    else:
        splits = [("dev", list(map(json.loads, args.dev.read_text().splitlines())))]
        if not args.eval_only:
            splits.append(("train", training_rows(tokenizer)))
    for split, rows in splits:
        for start in range(0, len(rows), args.batch):
            current = rows[start:start + args.batch]
            path = args.work / f"{split}-{start:04d}.pt"
            if path.exists():
                existing = torch.load(path, weights_only=True)
                if existing["rows"] != current or existing["visits"] != list(VISITS):
                    raise ValueError(f"Cache rows do not match {path}")
                continue
            batches, order = pack(tokenizer, current)
            print(f"{split}: {len(current)} questions in {len(batches)} batched NDIF traces", flush=True)
            states = read_positions(model, batches, addresses)[order]
            if states.shape[:2] != (len(current), len(VISITS)) or not states.isfinite().all():
                raise ValueError(f"Invalid numeric states {tuple(states.shape)}")
            save_cache(torch, path, {"rows": current, "visits": list(VISITS), "x": states})
            print(f"{split}: cached {start + len(current)}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
