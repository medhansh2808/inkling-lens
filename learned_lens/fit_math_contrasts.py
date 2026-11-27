"""Learn numeric readouts that distinguish equal-final arithmetic prompts."""

import argparse
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoTokenizer

from collect_paired import MODEL_ID
from fit_numeric import (base_candidates, blended_readouts, compact, load_split, predict,
                         training_targets)
from reference_lenses import VISITS
from train_paired import evaluate


def fit(features, targets, ridge, pair_weight):
    states = features.transpose(0, 1).contiguous()
    center = states.mean(1, keepdim=True)
    states = states - center
    scale = states.square().sum(-1).mean(1).sqrt().view(len(VISITS), 1, 1).clamp_min(1e-5)
    source = states / scale
    bias = targets.mean(0)
    labels = (targets - bias).expand(len(VISITS), -1, -1)
    if pair_weight:
        root = pair_weight ** 0.5
        variation = root * (source[:, 0::3] - source[:, 1::3])
        invariance = root * (source[:, 0::3] - source[:, 2::3])
        delta = root * (labels[:, 0::3] - labels[:, 1::3])
        source = torch.cat((source, variation, invariance), dim=1)
        labels = torch.cat((labels, delta, torch.zeros_like(delta)), dim=1)
    gram = source @ source.transpose(-1, -2)
    gram.diagonal(dim1=-2, dim2=-1).add_(ridge)
    weights = source.transpose(-1, -2) @ torch.linalg.solve(gram, labels)
    return {"center": center, "scale": scale, "weights": weights, "bias": bias}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--challenge", required=True, type=Path)
    parser.add_argument("--gate", required=True, type=Path)
    parser.add_argument("--extra", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.challenge.resolve() / "final-evals"))
    output = args.extra or args.work
    train, features = load_split(args.work, "train")
    dev, inputs = load_split(args.work, "dev")
    if args.extra:
        extra_rows, extra_features = load_split(args.extra, "train")
        train += extra_rows
        features = torch.cat((features, extra_features))
    if len(train) % 3:
        raise ValueError("Arithmetic contrasts must be grouped in triples")
    for a, b, c in zip(train[0::3], train[1::3], train[2::3], strict=True):
        if (len({r["group"] for r in (a, b, c)}) != 1 or a["intermediate"] == b["intermediate"]
                or a["intermediate"] != c["intermediate"]):
            raise ValueError("Invalid arithmetic triple")
        if a["family"] == "intermediate-arithmetic" and not a["answer"] == b["answer"] != c["answer"]:
            raise ValueError("Invalid same-final contrast")
    anchor = load_file(args.gate)
    if anchor["visits"].tolist() != list(VISITS):
        raise ValueError("Gate does not match the visit schedule")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    config = AutoConfig.from_pretrained(MODEL_ID, local_files_only=True)
    head = load_file(args.challenge / ".leaderboard/learned/head.safetensors")["weight"]
    head = head[:config.text_config.unpadded_vocab_size].float()
    ids, native, number = base_candidates(inputs, head, anchor["number_aliases"])
    del head
    methods = ("native", "learned", "hybrid", "product")
    reference = blended_readouts(ids, native, number, predict(anchor, inputs),
                                 anchor["threshold"].item(), anchor["temperature"].item(),
                                 methods[anchor["method"].item()])
    best = evaluate("reference", "dev", dev, reference, VISITS, tokenizer, output)
    train_targets = training_targets(train)
    for ridge in (0.03, 0.3):
        for pair_weight in (0, 0.5, 2.0):
            state = fit(features, train_targets, ridge, pair_weight)
            state.update({key: anchor[key] for key in ("visits", "number_aliases", "method",
                                                      "temperature", "threshold")})
            artifact = compact(state, 12)
            artifact["gate"] = anchor["gate"]
            artifact["offset"][:, 0] = anchor["offset"][:, 0]
            predictions = predict(artifact, inputs)
            for method in ("learned", "product", "hybrid"):
                for temperature in (0.035, 0.07):
                    threshold = anchor["threshold"].item()
                    ranks = blended_readouts(ids, native, number, predictions, threshold, temperature, method)
                    name = f"ridge{ridge:g}-pairs{pair_weight:g}-{method}-temp{temperature:g}"
                    score = evaluate(name, "dev", dev, ranks, VISITS, tokenizer, output)
                    if score > best:
                        best = score
                        artifact.update(method=torch.tensor(methods.index(method)),
                                        temperature=torch.tensor(temperature))
                        dst = output / "contrasts.safetensors"
                        temp = dst.with_suffix(".tmp")
                        save_file(artifact, temp)
                        temp.replace(dst)
                        print(f"Best matched arithmetic readout {score:.2%}: {name}", flush=True)


if __name__ == "__main__":
    main()
