"""Train a lookup readout on Inkling's transition into its text channel."""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoTokenizer

from collect_paired import MODEL_ID, save_cache, teacher_inputs
from entry.lenses import visit_address
from fit_transport import Transport, fit
from train_paired import evaluate, get_aliases, top_ids

VISITS = (17, 29, 41, 43, 45, 47)


def input_batches(tokenizer, rows):
    by_length = {}
    for i, row in enumerate(rows):
        ids = tokenizer.encode(row["model_input"], add_special_tokens=False)
        by_length.setdefault(len(ids), []).append((i, ids))
    batches, indices = [], []
    for group in by_length.values():
        for start in range(0, len(group), 8):
            order, ids = zip(*group[start:start + 8], strict=True)
            batches.append(torch.tensor(ids))
            indices.extend(order)
    return batches, torch.tensor(indices).argsort()


def read_pairs(model, source, teachers, addresses):
    import nnsight

    states, targets, teacher_ranks = [], [], []
    with model.session(remote=True):
        for tokens in source:
            with model.trace({"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}) as tracer:
                llm = model.model.language_model
                features = []
                for layer_index, run in addresses:
                    for _ in tracer.iter[run]:
                        layer = llm.layers[layer_index]
                        attention = layer.self_attn.o_proj.output[:, -1].to("cpu", torch.float16)
                        active = layer.output[:, -1].to("cpu", torch.float16)
                        features.append((active, attention))
                final_state = model.lm_head.input[:, -1].to("cpu", torch.float16)
                features[-1] = (final_state, features[-1][1])
                states.append(torch.stack([torch.stack(pair, dim=1) for pair in features], dim=1))
        for tokens in teachers:
            with model.trace({"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}):
                targets.append(model.lm_head.input[:, -1].to("cpu", torch.float16))
                teacher_ranks.append(model.output.logits[:, -1].float().topk(64).indices.cpu())
        nnsight.save(states)
        nnsight.save(targets)
        nnsight.save(teacher_ranks)
    return map(torch.cat, (states, targets, teacher_ranks))


def get_rows(root, split, limit):
    path = root / split / "manifest.json"
    rows = [row for row in json.loads(path.read_text())["rows"] if row["family"] == "lookup"]
    return rows if limit is None else rows[:limit]


def collect(destination, train_rows, dev_rows, tokenizer):
    from nnsight import TransformersModel

    rows = train_rows + dev_rows
    inputs, order = input_batches(tokenizer, rows)
    teachers, teacher_order = teacher_inputs(tokenizer, [dict(teacher_input=row["model_input"]) for row in rows])
    model = TransformersModel(MODEL_ID)
    addresses = [visit_address(model.config.text_config, visit) for visit in VISITS]
    print(f"NDIF lookup bridge: {len(train_rows)} train and {len(dev_rows)} dev questions, "
          f"{len(inputs)} source plus {len(teachers)} teacher traces", flush=True)
    states, teacher, ranks = read_pairs(model, inputs, teachers, addresses)
    states, teacher, ranks = states[order], teacher[teacher_order], ranks[teacher_order]
    if states.shape[:3] != (len(rows), len(VISITS), 2) or not states.isfinite().all():
        raise ValueError(f"Invalid lookup states {tuple(states.shape)}")
    save_cache(torch, destination, {"ids": [row["id"] for row in rows], "inputs": states,
                                   "teacher": teacher, "ranks": ranks, "visits": list(VISITS)})


def fit_readout(work, train_rows, dev_rows, tokenizer, cache, head_path):
    config = AutoConfig.from_pretrained(MODEL_ID, local_files_only=True)
    head = load_file(head_path)["weight"][:config.text_config.unpadded_vocab_size].float()
    size = len(train_rows)
    features, dev_features = cache["inputs"][:size], cache["inputs"][size:]
    targets, teacher_ids = cache["teacher"][:size], cache["ranks"][:size]
    options = get_aliases(tokenizer, train_rows, "cpu")
    match = (teacher_ids[:, None, :, None] == options[:, :, None]).any(-1)
    ranks = torch.arange(teacher_ids.shape[-1]).view(1, 1, -1)
    first_match = torch.where(match, ranks, teacher_ids.shape[-1]).amin(-1)
    verified = (first_match[:, 0] < 16) & (first_match[:, 0] < first_match[:, 1:].amin(-1))
    print(f"Verified training lookup states: {int(verified.sum())}/{size}", flush=True)
    if verified.sum() < 3:
        raise ValueError("Insufficient verified lookup targets")
    evaluate("native-channel-diagnostic", "lookup-dev", dev_rows, cache["ranks"][size:, None],
             (47,), tokenizer, work)

    best_score = -1
    for name, channels in (("active", (0,)), ("projected-attention", (1,)), ("both", (0, 1))):
        for pair_weight in (0.0, 2.0):
            for ridge in (0.1, 1.0):
                state = fit(features[:, :, channels], targets, verified, ridge, pair_weight)
                for mean in (0.0, 1.0):
                    variant = f"{name}-ridge{ridge:g}-pair{pair_weight:g}-mean{mean:g}"
                    reader = Transport(state, mean)
                    ids = top_ids(reader, dev_features[:, :, channels], head, 64)
                    score = evaluate(variant, "lookup-dev", dev_rows, ids, VISITS, tokenizer, work)
                    if score > best_score:
                        best_score = score
                        artifact = {key: value.contiguous() for key, value in state.items()}
                        artifact.update(channels=torch.tensor(channels), visits=torch.tensor(VISITS),
                                        mean_weight=torch.tensor(mean))
                        save_file(artifact, work / "best.safetensors")
                        print(f"Best lookup {score:.2%}: {variant}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--challenge", required=True, type=Path)
    parser.add_argument("--train", type=int, default=84)
    parser.add_argument("--dev", type=int, default=60)
    args = parser.parse_args()
    if args.train < 3 or args.train % 3 or args.dev < 3 or args.dev % 3:
        parser.error("sample sizes must be positive multiples of three")
    sys.path.insert(0, str(args.challenge.resolve() / "final-evals"))
    train_rows = get_rows(args.source, "train", args.train)
    dev_rows = get_rows(args.source, "dev", args.dev)
    if len(train_rows) != args.train or len(dev_rows) != args.dev:
        parser.error("sample sizes exceed the available rows")
    args.work.mkdir(parents=True, exist_ok=True)
    cache_path = args.work / "states.pt"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    if not cache_path.exists():
        collect(cache_path, train_rows, dev_rows, tokenizer)
    cache = torch.load(cache_path, weights_only=True)
    if cache["ids"] != [row["id"] for row in train_rows + dev_rows] or cache["visits"] != list(VISITS):
        raise ValueError("Lookup bridge cache does not match the requested rows or visits")
    head_path = args.challenge / ".leaderboard" / "learned" / "head.safetensors"
    fit_readout(args.work, train_rows, dev_rows, tokenizer, cache, head_path)


if __name__ == "__main__":
    main()
