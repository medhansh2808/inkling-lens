"""Compare fixed token boundaries for reading two-hop lookup activations."""

import argparse
import sys
from pathlib import Path

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

from baseline_entry.main import TOP_CANDIDATES, VISITS, question_boundary, token_position, visit_address
from collect_paired import MODEL_ID, save_cache
from train_paired import evaluate

POLICIES = ("question", "previous-token", "template-end")


def pack(rows, tokenizer):
    buckets = {}
    for index, row in enumerate(rows):
        prompt = row["model_input"]
        encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded["input_ids"]
        endpoint = len(ids) - 1
        marker = token_position(encoded["offset_mapping"], question_boundary(prompt), endpoint)
        positions = (marker, max(marker - 1, 0), endpoint)
        buckets.setdefault(len(ids), []).append((index, ids, positions))
    batches, order = [], []
    for bucket in buckets.values():
        for start in range(0, len(bucket), 6):
            indices, ids, positions = zip(*bucket[start:start + 6], strict=True)
            batches.append((torch.tensor(ids), torch.tensor(positions)))
            order.extend(indices)
    return batches, torch.tensor(order).argsort()


def read_batch(model, batches, addresses):
    rankings = []
    with model.session(remote=True):
        for ids, positions in batches:
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                llm = model.model.language_model
                visits = []
                for index, run in addresses:
                    for _ in tracer.iter[run]:
                        state = llm.layers[index].post_attention_layernorm.input
                        rows = torch.arange(state.shape[0], device="cpu")[:, None]
                        hidden = llm.norm(state[rows, positions.cpu()])
                        logits = model.lm_head(hidden).float()
                        visits.append(logits.topk(TOP_CANDIDATES).indices.to("cpu", torch.int32))
                rankings.append(torch.stack(visits, dim=1))
        nnsight.save(rankings)
    return torch.cat(rankings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--challenge", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.challenge.resolve() / "final-evals"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = TransformersModel(MODEL_ID)
    addresses = [visit_address(model.config.text_config, visit) for visit in VISITS]
    selected = 0
    for split in ("dev", "transfer"):
        rows = torch.load(args.work / f"{split}-0000.pt", weights_only=True)["rows"]
        ids = [row["id"] for row in rows]
        cache = args.work / f"boundary-{split}.pt"
        if cache.is_file():
            state = torch.load(cache, weights_only=True)
            if state["ids"] != ids or state["policies"] != list(POLICIES):
                raise ValueError(f"Ranking cache does not match {split}")
            ranks = state["ranks"]
        else:
            batches, order = pack(rows, tokenizer)
            print(f"Collecting {len(rows)} {split} lookup questions on NDIF", flush=True)
            ranks = read_batch(model, batches, addresses)[order]
            save_cache(torch, cache, {"ids": ids, "policies": list(POLICIES), "ranks": ranks})
        choices = range(len(POLICIES)) if split == "dev" else sorted({0, selected})
        scores = {i: evaluate(f"boundary-{POLICIES[i]}", split, rows, ranks[:, :, i], VISITS,
                              tokenizer, args.work) for i in choices}
        if split == "dev":
            selected = max(scores, key=scores.get)
            print(f"Selected {POLICIES[selected]} at {scores[selected]:.2%} in development", flush=True)


if __name__ == "__main__":
    main()
