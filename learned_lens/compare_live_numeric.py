"""Compare native and numeric readouts from the same live Inkling states."""

import argparse
import json
import sys
from pathlib import Path

from nnsight import TransformersModel
from transformers import AutoTokenizer

from collect_paired import MODEL_ID


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--challenge", required=True, type=Path)
    parser.add_argument("--structured", action="store_true")
    parser.add_argument("--no-fallback", action="store_true", help="Use the punctuation rule for long statements")
    parser.add_argument("--starter", action="store_true")
    parser.add_argument("--lookup", type=Path, help="Compare the existing numeric package with this lookup gate")
    parser.add_argument("--position-gate", type=Path, help="Choose the read position from the first visit")
    parser.add_argument("--calendar", type=Path, help="Compare the existing package with this calendar readout")
    parser.add_argument("--batch-size", type=int, default=24)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.no_fallback and not args.structured:
        parser.error("--no-fallback requires --structured")
    if not args.artifact.is_file():
        parser.error(f"Missing artifact: {args.artifact}")

    sys.path.insert(0, str(Path(__file__).resolve().with_name("baseline_entry")))
    from main import (VISITS, clean, load_calendar, load_inputs, load_lookup, load_numeric, load_position_gate,
                      question_boundary, read_batch, structured_boundary, structured_with_fallback, visit_address)

    sys.path.insert(0, str(args.challenge.resolve() / "final-evals"))
    from lens_eval import evaluate

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = TransformersModel(MODEL_ID)
    special = set(tokenizer.all_special_ids)
    addresses = [visit_address(model.config.text_config, visit) for visit in VISITS]
    decoder = load_numeric(args.artifact)
    lookup = None
    if args.lookup:
        lookup = load_lookup(args.lookup)
        if lookup is None:
            parser.error(f"Missing lookup gate: {args.lookup}")
    position_gate = load_position_gate(args.position_gate) if args.position_gate else None
    if args.position_gate and position_gate is None:
        parser.error(f"Missing position gate: {args.position_gate}")
    calendar = load_calendar(args.calendar) if args.calendar else None
    if args.calendar and calendar is None:
        parser.error(f"Missing calendar readout: {args.calendar}")
    boundary = structured_boundary if args.structured else question_boundary
    if args.lookup and args.structured and not args.no_fallback:
        boundary = structured_with_fallback
    inputs = load_inputs(tokenizer, args.dataset / "questions.jsonl", boundary)
    provided = {row["id"]: row["read_position"] for row in read_jsonl(args.dataset / "questions.jsonl")}
    truth = {row["id"]: row for row in read_jsonl(args.dataset / "truth.jsonl")}
    if set(truth) != {item for item, _, _ in inputs}:
        raise ValueError("Questions and truth must have the same IDs")

    if calendar:
        outputs = {"baseline": [], "calendar": []}
    else:
        outputs = {"numeric": [], "lookup": []} if lookup else {"native": [], "numeric": []}
    if args.starter:
        outputs["starter"] = []

    def decode(key, ranks):
        if key == "starter":
            return [tokenizer.decode([token]) or tokenizer.convert_ids_to_tokens(token)
                    for token in ranks[:10].tolist()]
        return clean(tokenizer, ranks, special)

    args.work.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(inputs), args.batch_size):
        batch = inputs[start:start + args.batch_size]
        print(f"Paired NDIF reads {start + 1}–{start + len(batch)}/{len(inputs)}", flush=True)
        starter_positions = [provided[item] for item, _, _ in batch] if args.starter else None
        endpoints = [provided[item] for item, _, _ in batch] if position_gate else None
        ranks = read_batch(model, [(ids, position) for _, ids, position in batch], addresses,
                           *decoder, compare_native=lookup is None and calendar is None,
                           starter_positions=starter_positions, lookup=lookup,
                           compare_lookup=lookup is not None and calendar is None,
                           position_gate=position_gate, endpoints=endpoints,
                           calendar=calendar, compare_calendar=calendar is not None)
        for (item, _, _), visits in zip(batch, ranks, strict=True):
            for choice, key in enumerate(outputs):
                outputs[key].append({"id": item, "readouts": [
                    {"layer": visit, "tokens": decode(key, both[choice])}
                    for visit, both in zip(VISITS, visits, strict=True)]})
        for key, rows in outputs.items():
            path = args.work / f"{key}-readouts.jsonl"
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))

    for key, rows in outputs.items():
        card = evaluate(rows, name=key, model="string-match", questions=truth, out_dir=args.work / key)
        print(key, card["overall"], {family: (row["passed"], row["n"])
                                      for family, row in card["families"].items()}, flush=True)


if __name__ == "__main__":
    main()
