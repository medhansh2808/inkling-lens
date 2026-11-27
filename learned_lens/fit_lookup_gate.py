"""Fit a visit-local, activation-only gate for the lookup attention readout."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file

from fit_numeric import load_split
from reference_lenses import VISITS

VISIT = 47


def labeled(work, split, lookup=False):
    rows, states = load_split(work, split)
    labels = torch.tensor([lookup or row.get("family", "").endswith("lookup") for row in rows])
    return states[:, VISITS.index(VISIT)], labels


def balanced_ridge(features, labels, penalty):
    weight = torch.where(labels, 0.5 / labels.sum(), 0.5 / (~labels).sum())
    center = weight @ features
    centered = features - center
    scale = centered.square().sum(-1).dot(weight).sqrt().clamp_min(1e-5)
    x = centered / scale * weight.sqrt()[:, None]
    y = (labels.float() - 0.5) * weight.sqrt()
    gram = x @ x.T
    gram.diagonal().add_(penalty)
    direction = ((x.T @ torch.linalg.solve(gram, y)) / scale).half()
    offset = 0.5 - center @ direction.float()
    return direction, offset


def summarize(name, x, y, direction, offset, cutoff):
    active = x @ direction.float() + offset >= cutoff
    successes, false_positives = (active & y).sum().item(), (active & ~y).sum().item()
    pos, neg = y.sum().item(), (~y).sum().item()
    print(f"{name}: routes {successes}/{pos} lookups, {false_positives}/{neg} controls", flush=True)


def merged(*parts):
    return tuple(torch.cat(items) for items in zip(*parts, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lookup", type=Path)
    parser.add_argument("mixed", type=Path)
    parser.add_argument("symbolic", type=Path)
    parser.add_argument("confirmation", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    train_x, train_y = merged(labeled(args.lookup, "train", True), labeled(args.mixed, "train"),
                              labeled(args.symbolic, "train"))
    dev_x, dev_y = merged(labeled(args.lookup, "dev", True), labeled(args.mixed, "dev"))

    best = (-1, -1, -1)
    chosen = None
    for penalty in (0.003, 0.01, 0.03, 0.1):
        direction, offset = balanced_ridge(train_x, train_y, penalty)
        margins = dev_x @ direction.float() + offset
        for cutoff in (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8):
            active = margins >= cutoff
            false_positives = (active & ~dev_y).sum().item()
            if false_positives:
                continue
            key = ((active & dev_y).sum().item(), cutoff, penalty)
            if key > best:
                best = key
                chosen = direction, offset, cutoff
    if chosen is None:
        raise ValueError("No gate separated development lookup and control states")
    direction, offset, cutoff = chosen
    print(f"Selected cutoff {cutoff:.2f}, ridge penalty {best[2]:g}", flush=True)
    summarize("Development", dev_x, dev_y, direction, offset, cutoff)
    held_x, held_y = merged(labeled(args.lookup, "transfer", True), labeled(args.confirmation, "dev"))
    summarize("Separate wording", held_x, held_y, direction, offset, cutoff)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    save_file({"direction": direction.contiguous(), "offset": offset, "cutoff": torch.tensor(cutoff),
               "visit": torch.tensor(VISIT), "head": torch.tensor(18)}, temp)
    temp.replace(args.output)


if __name__ == "__main__":
    main()
