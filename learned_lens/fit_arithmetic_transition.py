"""Test whether a compact map carries numeric evidence between paired boundaries."""

import argparse
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoTokenizer

from collect_paired import MODEL_ID
from fit_numeric import base_candidates, blended_readouts, predict
from reference_lenses import VISITS
from train_paired import evaluate

LATE = (44, 45, 46, 47)


def pair(root, split):
    source = torch.load(root / f"{split}-source.pt", weights_only=True)
    focused = torch.load(root / f"{split}-focused.pt", weights_only=True)
    if source["rows"] != focused["rows"] or source["visits"] != list(VISITS) or focused["visits"] != list(VISITS):
        raise ValueError(f"Mismatched arithmetic transition cache for {split}")
    return source["rows"], source["states"].float(), focused["states"].float()


def standardize(logits):
    return (logits - logits.mean(-1, keepdim=True)) / logits.std(-1, keepdim=True).clamp_min(1e-5)


def fit(source, targets, penalty, rank):
    source = source.transpose(0, 1).contiguous()
    targets = targets.transpose(0, 1).contiguous()
    center = source.mean(1, keepdim=True)
    centered = source - center
    scale = centered.square().sum(-1).mean(1).sqrt().clamp_min(1e-5)[:, None, None]
    normalized = centered / scale
    mean = targets.mean(1, keepdim=True)
    gram = normalized @ normalized.transpose(-1, -2)
    gram.diagonal(dim1=-2, dim2=-1).add_(penalty)
    weights = normalized.transpose(-1, -2) @ torch.linalg.solve(gram, targets - mean) / scale
    u, singular, v = torch.linalg.svd(weights, full_matrices=False)
    root = singular[:, :rank].sqrt()
    left = (u[:, :, :rank] * root[:, None]).half().contiguous()
    right = (v[:, :rank] * root[:, :, None]).half().contiguous()
    bias = (mean - (center @ left.float()) @ right.float()).squeeze(1).contiguous()
    return {"left": left, "right": right, "bias": bias}


def apply(state, x):
    return ((x.transpose(0, 1) @ state["left"].float()) @ state["right"].float()).transpose(0, 1) + state["bias"]


def ballots(number_scores, rows):
    options = torch.tensor([r["options"] for r in rows]) - 1
    gold = torch.tensor([r["value"] for r in rows]) - 1
    scores = number_scores.gather(-1, options[:, None, :].expand(-1, len(LATE), -1))
    votes = scores.argmax(-1)
    counts = torch.nn.functional.one_hot(votes, num_classes=5).sum(1)
    target = options.eq(gold[:, None])
    wins = (counts * target).sum(1) > counts.masked_fill(target, 0).amax(1)
    return int(wins.sum())


def choose(rows, source, focused, native):
    # Selection uses only folds of the 96 original training expressions.
    indices = torch.arange(len(rows))
    options = []
    for predict_delta in (False, True):
        target = focused - native if predict_delta else focused
        for penalty in (0.03, 0.3, 1.0):
            for rank in (4, 8):
                predictions = torch.empty_like(target)
                for fold in range(4):
                    hold = indices % 4 == fold
                    model = fit(source[~hold], target[~hold], penalty, rank)
                    predictions[hold] = apply(model, source[hold])
                if predict_delta:
                    predictions += native
                for strength in (0.5, 1.0):
                    score = ballots((1 - strength) * native + strength * predictions, rows)
                    options.append((score, predict_delta, penalty, rank, strength))
    return max(options, key=lambda option: (option[0], -option[3], option[2]))


def labeled(rows):
    return [{**row, "family": "arithmetic-transition", "intermediate": str(row["value"]),
             "options": [str(value) for value in row["options"]]} for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--challenge", required=True, type=Path)
    parser.add_argument("--anchor", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.challenge.resolve() / "final-evals"))
    train, source, focused = pair(args.work, "train")
    anchor = load_file(args.anchor)
    if anchor["visits"].tolist() != list(VISITS):
        raise ValueError("Numeric checkpoint uses a different visit schedule")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    config = AutoConfig.from_pretrained(MODEL_ID, local_files_only=True)
    head = load_file(args.challenge / ".leaderboard/learned/head.safetensors")["weight"]
    numeric_head = head[anchor["number_aliases"][:, 0]].float()
    slots = [VISITS.index(visit) for visit in LATE]
    train_native = standardize(source[:, slots] @ numeric_head.T)
    train_focused = standardize(focused[:, slots] @ numeric_head.T)
    wins, delta, penalty, rank, strength = choose(train, source[:, slots], train_focused, train_native)
    print(f"Train fold selection: {wins}/{len(train)} option ballots; delta {delta}, "
          f"rank {rank}, penalty {penalty:g}, strength {strength:g}", flush=True)
    target = train_focused - train_native if delta else train_focused
    state = fit(source[:, slots], target, penalty, rank)

    transfer, original, focused = pair(args.work, "transfer")
    new_native = standardize(original[:, slots] @ numeric_head.T)
    teacher = standardize(focused[:, slots] @ numeric_head.T)
    prediction = apply(state, original[:, slots])
    if delta:
        prediction += new_native
    prediction = (1 - strength) * new_native + strength * prediction
    print(f"Transfer option-ballot diagnostic: native {ballots(new_native, transfer)}/{len(transfer)}, "
          f"focused {ballots(teacher, transfer)}/{len(transfer)}, "
          f"learned {ballots(prediction, transfer)}/{len(transfer)}", flush=True)

    head = head[:config.text_config.unpadded_vocab_size].float()
    ids, base, native = base_candidates(original, head, anchor["number_aliases"])
    scores = predict(anchor, original)
    methods = ("native", "learned", "hybrid", "product")
    cutoff = anchor["threshold"].item()
    ranks = blended_readouts(ids, base, native, scores, cutoff, anchor["temperature"].item(),
                             methods[anchor["method"].item()])
    reference = evaluate("transition-baseline", "transfer", labeled(transfer), ranks, VISITS, tokenizer, args.work)
    # Fixed replacement of the conditional numeric distribution at late visits.
    adjusted = scores.clone()
    adjusted[:, slots, 1:100] = 0.7 * adjusted[:, slots, 1:100] + 0.3 * prediction * anchor["temperature"]
    adjusted[:, slots, 100:] *= 0.7
    ranks = blended_readouts(ids, base, native, adjusted, cutoff, anchor["temperature"].item(),
                             methods[anchor["method"].item()])
    score = evaluate("transition-decoder", "transfer", labeled(transfer), ranks, VISITS, tokenizer, args.work)
    if score > reference:
        save_file({**state, "visits": torch.tensor(LATE), "delta": torch.tensor(delta),
                   "strength": torch.tensor(strength)}, args.work / "transition.safetensors")


if __name__ == "__main__":
    main()
