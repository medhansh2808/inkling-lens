"""Fit visit-specific maps into Inkling's native answer space."""

import argparse
import hashlib
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoTokenizer

from collect_paired import MODEL_ID, VISITS
from train_paired import evaluate, load_split, top_ids


def fit(features, targets, correct, ridge, pair_weight):
    source = features.float().transpose(0, 1).contiguous()
    mean = source[:, correct].mean(dim=1, keepdim=True)
    centered = source - mean
    scale = centered[:, correct].square().mean(dim=(1, 3), keepdim=True).sqrt().clamp_min(1e-5)
    values = (centered / scale).flatten(2) / source[0, 0].numel() ** 0.5

    targets = targets.float()
    target_mean = targets[correct].mean(0)
    y = targets - target_mean
    basis, labels = [values[:, correct]], [y[correct]]
    if pair_weight:
        first = torch.arange(0, len(targets), 3, device=correct.device)
        strength = pair_weight ** 0.5
        changes = first[correct[first] & correct[first + 1]]
        invariant = first[correct[first] & correct[first + 2]]
        basis.extend((strength * (values[:, changes] - values[:, changes + 1]),
                      strength * (values[:, invariant] - values[:, invariant + 2])))
        labels.extend((strength * (y[changes] - y[changes + 1]), torch.zeros_like(y[invariant])))

    basis = torch.cat(basis, dim=1)
    labels = torch.cat(labels).expand(len(VISITS), -1, -1)
    gram = basis @ basis.transpose(-1, -2)
    gram.diagonal(dim1=-2, dim2=-1).add_(ridge)
    dual = torch.linalg.solve(gram, labels)
    return {"mean": mean, "scale": scale, "target_mean": target_mean, "basis": basis, "dual": dual}


class Transport:
    def __init__(self, state, mean_weight):
        self.state = state
        self.mean_weight = mean_weight

    def __call__(self, x):
        state = self.state
        source = (x.transpose(0, 1) - state["mean"]) / state["scale"]
        source = source.flatten(2) / x[0, 0].numel() ** 0.5
        result = (source @ state["basis"].transpose(-1, -2)) @ state["dual"]
        return result.transpose(0, 1) + self.mean_weight * state["target_mean"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("targets", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--challenge", required=True, type=Path)
    parser.add_argument("--head", required=True, type=Path)
    parser.add_argument("--dev-limit", type=int, default=108)
    args = parser.parse_args()

    sys.path.insert(0, str(args.challenge.resolve() / "final-evals"))
    teacher = torch.load(args.targets, weights_only=True)
    manifest = (args.source / "train" / "manifest.json").read_bytes()
    if teacher["manifest"] != hashlib.sha256(manifest).hexdigest():
        raise ValueError("Teacher targets and training manifest differ")
    train_rows, train = load_split(args.source, "train", "cpu", len(teacher["ids"]))
    if [row["id"] for row in train_rows] != teacher["ids"] or len(train_rows) % 3:
        raise ValueError("Expected aligned three-question groups")
    if teacher["teacher_correct"].sum() < 3:
        raise ValueError("Insufficient verified teacher targets")
    dev_rows, dev = load_split(args.source, "dev", "cpu", args.dev_limit)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    config = AutoConfig.from_pretrained(MODEL_ID, local_files_only=True)
    head = load_file(args.head)["weight"][:config.text_config.unpadded_vocab_size].float()

    best_score = -1
    for ridge in (0.1, 1.0, 10.0):
        for pair_weight in (0.0, 1.0):
            state = fit(train["x"], teacher["target"], teacher["teacher_correct"], ridge, pair_weight)
            for mean_weight in (0.0, 1.0):
                name = f"transport-ridge{ridge:g}-pair{pair_weight:g}-mean{mean_weight:g}"
                reader = Transport(state, mean_weight)
                ids = top_ids(reader, dev["x"], head, 64)
                score = evaluate(name, f"dev-first-{len(dev_rows)}", dev_rows, ids, VISITS, tokenizer, args.work)
                if score > best_score:
                    best_score = score
                    args.work.mkdir(parents=True, exist_ok=True)
                    path = args.work / "best.safetensors"
                    best = {key: value.contiguous() for key, value in state.items()}
                    best.update(mean_weight=torch.tensor(mean_weight), visits=torch.tensor(VISITS))
                    temp = path.with_suffix(".tmp")
                    save_file(best, temp)
                    temp.replace(path)
                    print(f"Best {score:.2%}: {name}", flush=True)


if __name__ == "__main__":
    main()
