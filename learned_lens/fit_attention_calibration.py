"""Choose a visit-47 fallback from paired attention and native readouts."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from baseline_entry.attention import fuse
from collect_paired import MODEL_ID
from probe_attention_heads import ENSEMBLE_OFFSET, ENSEMBLE_WEIGHTS
from train_paired import output_tokens


def outcomes(rows, tokenizer, ranks):
    decoded = output_tokens(tokenizer, ranks[:, None, :], 10)
    passed = []
    for row, (tokens,) in zip(rows, decoded, strict=True):
        names = {word.strip().lower() for word in row["options"]}
        target = row["intermediate"].strip().lower()
        vote = next((token.strip().lower() for token in tokens if token.strip().lower() in names), None)
        passed.append(vote == target)
    return torch.tensor(passed)


def candidates(data, tokenizer):
    native, heads = data["native"], data["attention"]
    variants = {"native": native, "one-head": heads[:, 0]}
    variants["ensemble"] = torch.stack([fuse(x, ENSEMBLE_WEIGHTS, ENSEMBLE_OFFSET, 32) for x in heads])
    paired = torch.cat((native[:, None, :], heads), dim=1)
    for weight in (0.5, 1.0, 2.0):
        variants[f"blend-{weight:g}"] = torch.stack(
            [fuse(x, (weight, *ENSEMBLE_WEIGHTS), ENSEMBLE_OFFSET, 32) for x in paired])
    return {key: outcomes(data["rows"], tokenizer, value) for key, value in variants.items()}


def groups(rows):
    lexical = torch.tensor([row["id"].startswith("lexical-") for row in rows])
    geo = torch.tensor([row["family"] == "geography" for row in rows])
    return {"lexical": lexical, "original lookup": ~lexical & ~geo, "original geography": geo}


def compare(scores, masks):
    return {key: (int((scores & group).sum()), int(group.sum())) for key, group in masks.items()}


def policy(named, features, spec):
    chosen = named[spec["method"]]
    if spec["feature"] is None:
        return chosen
    value = features[:, spec["feature"]] * spec["sign"]
    return torch.where(value >= spec["threshold"], chosen, named["native"])


def select(dev, named):
    features = dev["features"]
    masks = groups(dev["rows"])
    original = ~masks["lexical"]
    reference = int(named["native"][original].sum())
    best, spec = (-1, -1, -1), None
    for method in named:
        options = [{"method": method, "feature": None, "sign": 1, "threshold": 0.0}]
        if method != "native":
            for index, feature in enumerate(features.T):
                for sign in (-1, 1):
                    cuts = torch.quantile(feature * sign, torch.tensor((0.2, 0.35, 0.5, 0.65, 0.8)))
                    options.extend({"method": method, "feature": index, "sign": sign, "threshold": value}
                                   for value in cuts.tolist())
        for option in options:
            scores = policy(named, features, option)
            compound = int(scores[original].sum())
            if compound < reference:
                continue
            key = (int(scores.sum()), compound, option["feature"] is None)
            if key > best:
                best, spec = key, option
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    dev = torch.load(args.work / "dev.pt", weights_only=True)
    named = candidates(dev, tokenizer)
    spec = select(dev, named)
    (args.work / "policy.json").write_text(json.dumps(spec, indent=2) + "\n")
    for name, scores in named.items():
        print("Dev", name, compare(scores, groups(dev["rows"])), flush=True)
    print("Selected", spec, compare(policy(named, dev["features"], spec), groups(dev["rows"])), flush=True)
    transfer = torch.load(args.work / "transfer.pt", weights_only=True)
    masks = groups(transfer["rows"])
    named = candidates(transfer, tokenizer)
    for name in ("native", "one-head"):
        print("Transfer", name, compare(named[name], masks), flush=True)
    print("Transfer frozen", compare(policy(named, transfer["features"], spec), masks), flush=True)


if __name__ == "__main__":
    main()
