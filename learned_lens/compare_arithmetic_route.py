"""Test one activation-based position decision against the fixed punctuation policy."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

from collect_paired import MODEL_ID, save_cache
from train_paired import evaluate


def collect(model, batches, addresses, decoder):
    numeric, artifact, cutoff, temperature, method = decoder
    readouts, decisions, decision_states = [], [], []
    with model.session(remote=True):
        for tokens, offsets in batches:
            with model.trace({"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}) as tracer:
                language = model.model.language_model
                visits = []
                for visit, (layer, repeat) in enumerate(addresses):
                    for _ in tracer.iter[repeat]:
                        state = language.layers[layer].post_attention_layernorm.input
                        rows = torch.arange(len(tokens), device="cpu")[:, None]
                        hidden = language.norm(state[rows, offsets.cpu()])
                        if visit == 0:
                            decision_states.append(hidden[:, 0].to("cpu", torch.float16))
                            initial = hidden[:, 0].half().float()
                            direction = artifact["gate"][0].to(initial.device, dtype=torch.float32)
                            margin = initial @ direction + artifact["offset"][0, 0].to(initial.device)
                            # The router sees one activation before choosing the shared read position.
                            use_endpoint = (margin >= cutoff).cpu()
                        logits = model.lm_head(hidden).float()
                        ranks = [numeric.rank(z, x, visit, artifact, cutoff, temperature, method, 64)
                                 for x, z in zip(hidden.flatten(0, 1), logits.flatten(0, 1), strict=True)]
                        ranks = torch.stack(ranks).reshape(len(tokens), 2, 64).cpu()
                        visits.append(ranks)
                readouts.append(torch.stack(visits, dim=1))
                decisions.append(use_endpoint)
        nnsight.save(readouts)
        nnsight.save(decisions)
        nnsight.save(decision_states)
    return torch.cat(readouts), torch.cat(decisions), torch.cat(decision_states)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--challenge", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().with_name("baseline_entry")))
    from main import VISITS, load_inputs, load_numeric, structured_with_fallback, visit_address

    sys.path.insert(0, str(args.challenge.resolve() / "final-evals"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    file = args.dataset / "questions.jsonl"
    items = load_inputs(tokenizer, file, structured_with_fallback)
    endpoints = {row["id"]: row["read_position"] for row in map(json.loads, file.read_text().splitlines())}
    buckets = defaultdict(list)
    for index, (item, ids, start) in enumerate(items):
        buckets[ids.shape[-1]].append((index, ids, (start, endpoints[item])))
    batches, order = [], []
    for bucket in buckets.values():
        for start in range(0, len(bucket), 6):
            index, ids, positions = zip(*bucket[start:start + 6], strict=True)
            order.extend(index)
            batches.append((torch.cat(ids), torch.tensor(positions)))
    decoder = load_numeric(args.artifact)
    if decoder[1] is None:
        raise ValueError(f"Missing decoder: {args.artifact}")
    model = TransformersModel(MODEL_ID)
    config = model.config.text_config
    addresses = [visit_address(config, visit) for visit in VISITS]
    print(f"NDIF position gate on {len(items)} questions in {len(batches)} forwards", flush=True)
    ranks, route, decision_states = collect(model, batches, addresses, decoder)
    order = torch.tensor(order).argsort()
    ranks, route, decision_states = ranks[order], route[order], decision_states[order]
    args.work.mkdir(parents=True, exist_ok=True)
    save_cache(torch, args.work / "ranks.pt", {"ids": [item for item, *_ in items],
                                               "ranks": ranks, "route": route,
                                               "gate_states": decision_states})
    truth = {row["id"]: row for row in map(json.loads, (args.dataset / "truth.jsonl").read_text().splitlines())}
    rows = [truth[item] for item, *_ in items]
    by_family = defaultdict(lambda: [0, 0])
    for row, active in zip(rows, route.tolist(), strict=True):
        by_family[row["family"]][int(active)] += 1
    print("Route counts [structured, endpoint]", dict(by_family), flush=True)
    fixed, endpoint = ranks.unbind(2)
    routed = torch.where(route[:, None, None], endpoint, fixed)
    evaluate("fixed-boundary", "confirmation", rows, fixed, VISITS, tokenizer, args.work)
    evaluate("activation-routed", "confirmation", rows, routed, VISITS, tokenizer, args.work)


if __name__ == "__main__":
    main()
