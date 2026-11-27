"""Compare native number ranks with the model's own numeral embedding basis."""

import argparse
import json
from collections import Counter
from pathlib import Path

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

from baseline_entry.main import VISITS, load_inputs, structured_with_fallback, visit_address
from collect_paired import MODEL_ID, save_cache
from collect_visit_rankings import batch_inputs
from paired_tasks import encode_aliases

VIEWS = ("pre-moe", "post-layer")
METHODS = ("native numbers", "embedding cosine", "decorrelated embedding")


def read_batch(model, batches, addresses, token_ids):
    results = []
    basis = []
    with model.session(remote=True):
        for ids, positions in batches:
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                llm = model.model.language_model
                if not basis:
                    embedding = llm.embed_tokens(token_ids).to("cpu", torch.float32)
                    embedding = embedding - embedding.mean(0)
                    embedding = torch.nn.functional.normalize(embedding, dim=-1)
                    gram = embedding @ embedding.T
                    gram.diagonal().add_(0.1)
                    inverse = torch.linalg.solve(gram.float(), embedding)
                    basis.extend((embedding, inverse))
                visits = []
                for index, run in addresses:
                    for _ in tracer.iter[run]:
                        layer = llm.layers[index]
                        rows = torch.arange(len(ids), device="cpu")
                        selected = positions.cpu()
                        first = layer.post_attention_layernorm.input[rows, selected]
                        last = layer.output[rows, selected].to(first.device)
                        hidden = llm.norm(torch.stack((first, last), dim=1))
                        all_scores = model.lm_head(hidden).float()
                        native = all_scores[..., token_ids.to(all_scores.device)].cpu()
                        normalized = torch.nn.functional.normalize(hidden.float(), dim=-1)
                        cosine = (normalized @ basis[0].to(normalized.device).T).cpu()
                        decorrelated = (normalized @ basis[1].to(normalized.device).T).cpu()
                        scores = torch.stack((native, cosine, decorrelated), dim=2)
                        visits.append(scores.argsort(dim=-1, descending=True).to(torch.int16) + 1)
                results.append(torch.stack(visits, dim=1))
        nnsight.save(results)
    return torch.cat(results)


def summarize(rows, rankings):
    outcomes = Counter()
    for row, scores in zip(rows, rankings.tolist(), strict=True):
        expected = int(row["intermediate"])
        options = {int(value) for value in row["options"]}
        for visit, views in zip(VISITS, scores, strict=True):
            for view, methods in zip(VIEWS, views, strict=True):
                for method, order in zip(METHODS, methods, strict=True):
                    vote = next((number for number in order[:10] if number in options), None)
                    outcomes[method, visit, view] += vote == expected
    for method in METHODS:
        options = [(n, visit, view) for (name, visit, view), n in outcomes.items() if name == method]
        print(method, sorted(options, reverse=True)[:5], f"out of {len(rows)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("datasets", nargs="+", type=Path)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = TransformersModel(MODEL_ID)
    items, rows = [], []
    for dataset in args.datasets:
        truth = {r["id"]: r for r in map(json.loads, (dataset / "truth.jsonl").read_text().splitlines())}
        for item, ids, position in load_inputs(tokenizer, dataset / "questions.jsonl", structured_with_fallback):
            row = truth[item]
            if "arithmetic" in row["family"]:
                items.append((item, ids, position))
                rows.append(row)
    batches, order = batch_inputs(items)
    config = model.config.text_config
    addresses = [visit_address(config, visit) for visit in VISITS]
    token_ids = torch.tensor([encode_aliases(tokenizer, str(i))[0] for i in range(1, 100)])
    print(f"NDIF numeric bases for {len(rows)} arithmetic questions", flush=True)
    rankings = read_batch(model, batches, addresses, token_ids)[order]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_cache(torch, args.output, {"rows": rows, "ranks": rankings, "visits": list(VISITS)})
    summarize(rows, rankings)


if __name__ == "__main__":
    main()
