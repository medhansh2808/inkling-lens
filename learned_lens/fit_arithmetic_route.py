"""Fit an early arithmetic detector for choosing the shared read position."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

from collect_paired import MODEL_ID
from fit_lookup_gate import balanced_ridge, merged
from fit_numeric import load_split
from reference_lenses import VISITS
from train_paired import evaluate


def rows_states(folder, split):
    rows, states = load_split(folder, split)
    targets = torch.tensor([row.get("numeric", "arithmetic" in row.get("family", "")) for row in rows])
    return states[:, 0], targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--challenge", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.challenge.resolve() / "final-evals"))
    root = args.root
    train = merged(*(rows_states(root / name, "train") for name in (
        "math-contrasts", "numeric-pilot", "numeric-symbolic", "lookup-lexical")))
    dev, labels = merged(rows_states(root / "math-contrasts", "dev"),
                          rows_states(root / "lookup-lexical", "dev"))
    best, selected = (-1, -1.0, -1.0), None
    for penalty in (0.003, 0.01, 0.03, 0.1):
        direction, bias = balanced_ridge(*train, penalty)
        margins = dev @ direction.float() + bias
        for cutoff in (0.45, 0.5, 0.55, 0.6, 0.65, 0.7):
            use_endpoint = margins >= cutoff
            if (use_endpoint & ~labels).any():
                continue
            key = (int((use_endpoint & labels).sum()), cutoff, penalty)
            if key > best:
                best = key
                selected = direction, bias, cutoff
    if selected is None:
        raise ValueError("No arithmetic route was conservative on development controls")
    direction, bias, cutoff = selected
    print(f"Learned gate routes {best[0]}/{int(labels.sum())} arithmetic examples in development, "
          f"0/{int((~labels).sum())} controls", flush=True)
    data = torch.load(args.run / "ranks.pt", weights_only=True)
    rows = {row["id"]: row for row in map(json.loads, (args.dataset / "truth.jsonl").read_text().splitlines())}
    rows = [rows[item] for item in data["ids"]]
    route = data["gate_states"].float() @ direction.float() + bias >= cutoff
    family_counts = defaultdict(lambda: [0, 0])
    for row, choice in zip(rows, route.tolist(), strict=True):
        family_counts[row["family"]][int(choice)] += 1
    print("Route counts [structured, endpoint]", dict(family_counts), flush=True)
    fixed, endpoint = data["ranks"].unbind(2)
    picked = torch.where(route[:, None, None], endpoint, fixed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    evaluate("fixed-boundary", "gate-holdout", rows, fixed, VISITS, tokenizer, args.run)
    evaluate("learned-position-gate", "gate-holdout", rows, picked, VISITS, tokenizer, args.run)
    save_file({"direction": direction.contiguous(), "bias": bias, "cutoff": torch.tensor(cutoff)},
              args.run / "position-gate.safetensors")


if __name__ == "__main__":
    main()
