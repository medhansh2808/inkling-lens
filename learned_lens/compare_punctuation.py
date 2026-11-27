"""Compare a punctuation policy with question-mark readouts, reusing unchanged rows."""

import argparse
import json
import sys
from pathlib import Path

from nnsight import TransformersModel
from transformers import AutoTokenizer

from baseline_entry.main import VISITS, clean, load_inputs, read_batch, structured_boundary, visit_address
from collect_paired import MODEL_ID


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", type=Path)
    parser.add_argument("truth", type=Path)
    parser.add_argument("reference", type=Path, help="Readouts made with the question-mark policy")
    parser.add_argument("work", type=Path)
    parser.add_argument("--challenge", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.challenge.resolve() / "final-evals"))
    from lens_eval import evaluate

    rows = read_jsonl(args.questions)
    truth = {row["id"]: row for row in read_jsonl(args.truth)}
    readouts = {row["id"]: row for row in read_jsonl(args.reference)}
    if set(truth) != set(readouts) or set(truth) != {row["id"] for row in rows}:
        raise ValueError("Questions, truth, and reference readouts must have the same IDs")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    special = set(tokenizer.all_special_ids)
    baseline = {item: position for item, _, position in load_inputs(tokenizer, args.questions)}
    changed = [(item, ids, position)
               for item, ids, position in load_inputs(tokenizer, args.questions, structured_boundary)
               if position != baseline[item]]

    if changed:
        model = TransformersModel(MODEL_ID)
        addresses = [visit_address(model.config.text_config, visit) for visit in VISITS]
        print(f"NDIF punctuation comparison for {len(changed)}/{len(rows)} changed questions", flush=True)
        ranks = read_batch(model, [(ids, position) for _, ids, position in changed], addresses,
                           None, None, None, None, None)
        for (item, _, _), per_visit in zip(changed, ranks, strict=True):
            readouts[item] = {"id": item, "readouts": [
                {"layer": visit, "tokens": clean(tokenizer, tokens, special)}
                for visit, tokens in zip(VISITS, per_visit, strict=True)]}
    outputs = [readouts[row["id"]] for row in rows]
    args.work.mkdir(parents=True, exist_ok=True)
    (args.work / "readouts.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in outputs))
    result = evaluate(outputs, name="structured-punctuation",
                      model="string-match", questions=truth, out_dir=args.work)
    print(result["overall"], {key: (row["passed"], row["n"]) for key, row in result["families"].items()}, flush=True)


if __name__ == "__main__":
    main()
