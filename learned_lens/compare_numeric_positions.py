"""Measure a punctuation change with two independent readouts of the same forward pass."""

import argparse
import json
import sys
from pathlib import Path

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

from collect_paired import MODEL_ID


def read_pair(model, inputs, addresses, decoder, count):
    numeric, artifact, threshold, temperature, method = decoder
    results = []
    with model.session(remote=True):
        for ids, old, new in inputs:
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                llm = model.model.language_model
                visits = []
                for visit, (layer, run) in enumerate(addresses):
                    for _ in tracer.iter[run]:
                        state = llm.layers[layer].post_attention_layernorm.input
                        hidden = llm.norm(torch.stack((state[0, old], state[0, new])))
                        logits = model.lm_head(hidden).float()
                        first = numeric.rank(logits[0], hidden[0], visit, artifact, threshold, temperature, method, count)
                        second = numeric.rank(logits[1], hidden[1], visit, artifact, threshold, temperature, method, count)
                        visits.append(torch.stack((first, second)).cpu())
                results.append(torch.stack(visits))
        nnsight.save(results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--challenge", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().with_name("baseline_entry")))
    from main import (TOP_CANDIDATES, VISITS, clean, load_inputs, load_numeric,
                      structured_boundary, structured_with_fallback, visit_address)

    sys.path.insert(0, str(args.challenge / "final-evals"))
    from lens_eval import evaluate

    if not args.artifact.is_file():
        raise ValueError(f"Missing decoder {args.artifact}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    path = args.dataset / "questions.jsonl"
    original = load_inputs(tokenizer, path, structured_boundary)
    fallback = load_inputs(tokenizer, path, structured_with_fallback)
    inputs = [(item, ids, old, new)
              for (item, ids, old), (_, _, new) in zip(original, fallback, strict=True) if old != new]
    if not inputs:
        raise ValueError("The two position policies selected the same tokens")
    changed = {item for item, *_ in inputs}
    truth = {row["id"]: row for row in map(json.loads, (args.dataset / "truth.jsonl").read_text().splitlines())
             if row["id"] in changed}
    if set(truth) != changed:
        raise ValueError("Missing truth for changed questions")
    model = TransformersModel(MODEL_ID)
    addresses = [visit_address(model.config.text_config, visit) for visit in VISITS]
    decoder = load_numeric(args.artifact)
    special = set(tokenizer.all_special_ids)
    print(f"Paired NDIF position comparison for {len(inputs)} changed questions", flush=True)
    annotations = {"punctuation": [], "fallback": []}
    for start in range(0, len(inputs), 24):
        batch = inputs[start:start + 24]
        ranks = read_pair(model, [(ids, old, new) for _, ids, old, new in batch],
                          addresses, decoder, TOP_CANDIDATES)
        for (item, _, _, _), visits in zip(batch, ranks, strict=True):
            for choice, results in enumerate(annotations.values()):
                results.append({"id": item, "readouts": [
                    {"layer": visit, "tokens": clean(tokenizer, both[choice], special)}
                    for visit, both in zip(VISITS, visits, strict=True)]})
    for name, rows in annotations.items():
        card = evaluate(rows, name=name, model="string-match", questions=truth, out_dir=args.work / name)
        print(name, card["overall"], flush=True)


if __name__ == "__main__":
    main()
