"""Fit and evaluate a numeric decoder that augments the original vocabulary scores."""

import argparse
import itertools
import json
import math
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoTokenizer

from collect_paired import MODEL_ID
from paired_tasks import encode_aliases
from reference_lenses import VISITS
from train_paired import evaluate


def load_split(work, split):
    shards = [torch.load(path, weights_only=True) for path in sorted(work.glob(f"{split}-*.pt"))]
    if not shards or any(shard["visits"] != list(VISITS) for shard in shards):
        raise ValueError(f"Missing or incompatible {split} cache")
    return [row for shard in shards for row in shard["rows"]], torch.cat([shard["x"] for shard in shards]).float()


def fit(states, targets, ridge):
    features = states.transpose(0, 1).contiguous()
    center = features.mean(1, keepdim=True)
    centered = features - center
    scale = centered.square().sum(-1).mean(1, keepdim=True).sqrt().unsqueeze(-1).clamp_min(1e-5)
    x = centered / scale
    target_mean = targets.mean(0)
    gram = x @ x.transpose(-1, -2)
    gram.diagonal(dim1=-2, dim2=-1).add_(ridge)
    coefficients = torch.linalg.solve(gram, (targets - target_mean).expand(len(VISITS), -1, -1))
    weights = x.transpose(-1, -2) @ coefficients
    return {"center": center, "scale": scale, "weights": weights, "bias": target_mean}


def training_targets(rows):
    numeric = torch.tensor([row["numeric"] and 1 <= int(row["intermediate"]) <= 99 for row in rows])
    values = torch.tensor([int(row["intermediate"]) if flag else 0 for row, flag in zip(rows, numeric, strict=True)])
    direct = F.one_hot(values, num_classes=100)[:, 1:]
    digits = torch.cat((F.one_hot(values // 10, num_classes=10), F.one_hot(values % 10, num_classes=10)), -1)
    return torch.cat((numeric[:, None], direct, digits * numeric[:, None]), -1).float()


def base_candidates(states, head, number_aliases):
    number_ids = number_aliases[:, 0]
    ids, base_scores, native_scores = [], [], []
    is_number = torch.zeros(len(head), dtype=torch.bool)
    is_number[number_ids] = True
    for x in states.split(6):
        logits = x @ head.T
        values, top = logits.topk(64)
        values = values.masked_fill(is_number[top], -torch.inf)
        base_scores.append(torch.cat((values, logits[..., number_ids]), -1) - logits.logsumexp(-1, keepdim=True))
        aliases = logits[..., number_aliases.clamp_min(0)].masked_fill(number_aliases < 0, -torch.inf)
        native_scores.append(aliases.logsumexp(-1).log_softmax(-1))
        ids.append(torch.cat((top, number_ids.expand(*top.shape[:-1], -1)), -1))
    return torch.cat(ids), torch.cat(base_scores), torch.cat(native_scores)


def blended_readouts(ids, base, native, predictions, threshold, temperature, method, enabled=None):
    number = torch.arange(1, 100)
    weight = ((predictions[..., :1] - threshold) / (1 - threshold)).clamp(0, 0.98)
    if enabled is not None:
        weight = weight * enabled[..., None]
    class_scores = predictions[..., 1:100]
    digit_scores = predictions[..., 100:110][..., number // 10] + predictions[..., 110:120][..., number % 10]
    learned = ((class_scores + 0.35 * digit_scores) / temperature).log_softmax(-1)
    if method == "native":
        number_log_probs = native
    elif method == "learned":
        number_log_probs = learned
    elif method == "product":
        number_log_probs = (learned + 0.25 * native).log_softmax(-1)
    else:
        number_log_probs = torch.logaddexp(native, learned) - math.log(2)
    blended = base + torch.log1p(-weight)
    blended[..., -99:] = torch.logaddexp(blended[..., -99:], number_log_probs + weight.log())
    return ids.gather(-1, blended.topk(64).indices)


def native_support(baseline, aliases):
    return torch.isin(baseline[..., :10], aliases[aliases >= 0]).any(-1)


def tune_routing(work, rows, ids, base, native, state, prediction, method, tokenizer):
    from lens_eval.scoring import plurality

    baseline = ids.gather(-1, base.topk(64).indices)
    root = work / "results"
    first = root / "pre-moe/dev/results.jsonl"
    base_votes = [row["layer_votes"] for row in map(json.loads, first.read_text().splitlines())]
    numbers = native_support(baseline, state["number_aliases"])
    labels = [str(visit) for visit in VISITS]
    sizes = Counter(row["family"] for row in rows)
    best = (-1.0, -len(VISITS), False)
    for protect in (False, True):
        enabled = ~numbers if protect else None
        ranks = blended_readouts(ids, base, native, prediction, state["threshold"].item(),
                                 state["temperature"].item(), method, enabled)
        name = f"numeric-routing-source-protect{int(protect)}"
        evaluate(name, "dev", rows, ranks, VISITS, tokenizer, work)
        results = root / name / "dev/results.jsonl"
        new_votes = [row["layer_votes"] for row in map(json.loads, results.read_text().splitlines())]
        for count in range(4):
            for choice in itertools.combinations(labels, count):
                enabled_visits = set(choice)
                passed = Counter()
                for row, old, new in zip(rows, base_votes, new_votes, strict=True):
                    votes = {visit: (new if visit in enabled_visits else old).get(visit) for visit in labels}
                    votes = {visit: option for visit, option in votes.items() if option is not None}
                    passed[row["family"]] += plurality(votes, row["intermediate"])
                score = sum(passed[family] / size for family, size in sizes.items()) / len(sizes)
                key = (score, -count, protect)
                if key > best:
                    best = key
                    selected = enabled_visits
                    selected_protect = protect

    mask = torch.tensor([label in selected for label in labels])
    enabled = (mask & ~numbers) if selected_protect else mask
    ranks = blended_readouts(ids, base, native, prediction, state["threshold"].item(),
                             state["temperature"].item(), method, enabled)
    score = evaluate("numeric-routed", "dev", rows, ranks, VISITS, tokenizer, work)
    destination = work / "routed-best.safetensors"
    temp = destination.with_suffix(".tmp")
    save_file({**state, "enabled_visits": mask, "protect_native": torch.tensor(selected_protect)}, temp)
    temp.replace(destination)
    print(f"Routed numeric head {score:.2%}; visits {[visit for visit, use in zip(VISITS, mask.tolist()) if use]}; "
          f"protect native numbers={selected_protect}", flush=True)


def predict(state, features):
    if "left" in state:
        x = features.transpose(0, 1)
        gate = (x * state["gate"].float()[:, None]).sum(-1, keepdim=True)
        projected = x @ state["left"].float()
        if "bend" in state:
            projected = F.silu(projected + state["bend"][:, None])
        numeric = projected @ state["right"].float()
        return torch.cat((gate, numeric), -1).transpose(0, 1) + state["offset"]
    hidden = (features.transpose(0, 1) - state["center"]) / state["scale"]
    return (hidden @ state["weights"]).transpose(0, 1) + state["bias"]


def compact(state, rank):
    weights = state["weights"] / state["scale"]
    offset = state["bias"] - (state["center"] @ weights).squeeze(1)
    left, singular, right = torch.linalg.svd(weights[:, :, 1:], full_matrices=False)
    root = singular[:, :rank].sqrt()
    artifact = {key: state[key] for key in ("threshold", "temperature", "method", "number_aliases", "visits")}
    artifact.update(gate=weights[:, :, 0].half().contiguous(), offset=offset.contiguous(),
                    left=(left[:, :, :rank] * root[:, None]).half().contiguous(),
                    right=(right[:, :rank] * root[:, :, None]).half().contiguous())
    return artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--challenge", required=True, type=Path)
    parser.add_argument("--artifact", type=Path, help="Score a frozen artifact without fitting it")
    parser.add_argument("--compact", action="store_true", help="Select a compact rank using development questions")
    parser.add_argument("--calibrate", action="store_true", help="Select a fixed visit schedule on development questions")
    parser.add_argument("--extra-train", action="append", type=Path, default=[])
    args = parser.parse_args()
    if (args.compact or args.calibrate) and not args.artifact:
        parser.error("--compact and --calibrate require --artifact")
    if args.compact and args.calibrate:
        parser.error("Run compression before route calibration")
    sys.path.insert(0, str(args.challenge.resolve() / "final-evals"))

    dev_rows, dev = load_split(args.work, "dev")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    config = AutoConfig.from_pretrained(MODEL_ID, local_files_only=True)
    head = load_file(args.challenge / ".leaderboard/learned/head.safetensors")["weight"][:config.text_config.unpadded_vocab_size].float()
    aliases = [encode_aliases(tokenizer, str(n)) for n in range(1, 100)]
    width = max(map(len, aliases))
    number_aliases = torch.tensor([ids + [-1] * (width - len(ids)) for ids in aliases])
    ids, base, native = base_candidates(dev, head, number_aliases)
    split = "confirmation" if args.artifact and not (args.compact or args.calibrate) else "dev"
    evaluate("pre-moe", split, dev_rows, ids.gather(-1, base.topk(64).indices), VISITS, tokenizer, args.work)
    methods = ("native", "learned", "hybrid", "product")
    if args.artifact:
        state = load_file(args.artifact)
        if state["visits"].tolist() != list(VISITS) or not torch.equal(state["number_aliases"], number_aliases):
            raise ValueError("Frozen artifact has a different visit schedule or vocabulary")
        threshold, temperature = state["threshold"].item(), state["temperature"].item()
        method = methods[state["method"].item()]
        if args.calibrate:
            tune_routing(args.work, dev_rows, ids, base, native, state, predict(state, dev), method, tokenizer)
        elif args.compact:
            best = -1
            for rank in (8, 12, 16):
                candidate = compact(state, rank)
                ranks = blended_readouts(ids, base, native, predict(candidate, dev), threshold, temperature, method)
                score = evaluate(f"numeric-compact-{rank}", split, dev_rows, ranks, VISITS, tokenizer, args.work)
                if score > best:
                    best = score
                    path = args.work / "compact-best.safetensors"
                    tmp = path.with_suffix(".tmp")
                    save_file(candidate, tmp)
                    tmp.replace(path)
                    print(f"Best compact numeric head {score:.2%}, rank {rank}, {path.stat().st_size} bytes", flush=True)
        else:
            enabled = state.get("enabled_visits")
            if state.get("protect_native", False):
                baseline = ids.gather(-1, base.topk(64).indices)
                enabled = enabled & ~native_support(baseline, number_aliases)
            ranks = blended_readouts(ids, base, native, predict(state, dev), threshold, temperature, method, enabled)
            evaluate("numeric-frozen", split, dev_rows, ranks, VISITS, tokenizer, args.work)
        return

    rows, x = load_split(args.work, "train")
    extra = [load_split(folder, "train") for folder in args.extra_train]
    rows.extend(row for batch, _ in extra for row in batch)
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Training sources contain duplicate IDs")
    if extra:
        x = torch.cat([x, *(features for _, features in extra)])
    targets = training_targets(rows)
    best_score = -1
    for ridge in (0.03, 0.3, 3.0):
        model = fit(x, targets, ridge)
        prediction = predict(model, dev)
        for threshold in (0.4, 0.65, 0.85):
            for method in methods:
                temp = 0.035
                ranks = blended_readouts(ids, base, native, prediction, threshold, temp, method)
                name = f"numeric-{method}-ridge{ridge:g}-gate{threshold:g}"
                score = evaluate(name, "dev", dev_rows, ranks, VISITS, tokenizer, args.work)
                if score > best_score:
                    best_score = score
                    state = {key: value.contiguous() for key, value in model.items()}
                    state.update(threshold=torch.tensor(threshold), temperature=torch.tensor(temp),
                                 method=torch.tensor(methods.index(method)),
                                 number_aliases=number_aliases,
                                 visits=torch.tensor(VISITS))
                    path = args.work / "best.safetensors"
                    temp_path = path.with_suffix(".tmp")
                    save_file(state, temp_path)
                    temp_path.replace(path)
                    print(f"Best development score {score:.2%}: {name}", flush=True)


if __name__ == "__main__":
    main()
