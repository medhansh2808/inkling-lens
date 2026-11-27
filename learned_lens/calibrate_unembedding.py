"""Compare full-vocabulary logit calibration on stored NDIF activations."""

import argparse
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoTokenizer

from collect_paired import MODEL_ID
from fit_numeric import load_split
from reference_lenses import VISITS
from train_paired import evaluate


@torch.inference_mode()
def rankings(features, head, background, strengths):
    output = [[] for _ in strengths]
    norm = head.norm(dim=-1).clamp_min(1e-6)
    prior = background @ head.T
    scales = {power: (norm.median() / norm).pow(power) for _, power in strengths}
    for x in features.split(4):
        raw = x @ head.T
        for i, (center, power) in enumerate(strengths):
            scores = (raw - center * prior) * scales[power]
            output[i].append(scores.topk(64).indices)
    return [torch.cat(batch) for batch in output]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev", type=Path)
    parser.add_argument("confirmation", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--challenge", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.challenge.resolve() / "final-evals"))

    calibration_rows, calibration = load_split(args.dev, "train")
    tagged = torch.tensor([row["numeric"] for row in calibration_rows])
    background = 0.5 * (calibration[tagged].mean(0) + calibration[~tagged].mean(0))
    dev_rows, dev = load_split(args.dev, "dev")
    confirm_rows, confirm = load_split(args.confirmation, "dev")
    config = AutoConfig.from_pretrained(MODEL_ID, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    path = args.challenge / ".leaderboard/learned/head.safetensors"
    head = load_file(path)["weight"][:config.text_config.unpadded_vocab_size].float()
    strengths = [(0.0, 0.0), (0.0, 0.5), (0.0, 1.0), (0.25, 0.0), (0.50, 0.0), (0.75, 0.0),
                 (0.25, 0.5), (0.50, 0.5), (0.75, 0.5)]

    best = -1
    for (center, power), ids in zip(strengths, rankings(dev, head, background, strengths), strict=True):
        name = f"center{center:g}-norm{power:g}"
        score = evaluate(name, "dev", dev_rows, ids, VISITS, tokenizer, args.work)
        if score > best:
            best, selected = score, (center, power)
    print(f"Selected on development: {best:.2%}, centering {selected[0]:g}, normalization {selected[1]:g}", flush=True)
    for name, ids in zip(("pre-moe", "frozen-calibration"),
                         rankings(confirm, head, background, [(0.0, 0.0), selected]), strict=True):
        evaluate(name, "confirmation", confirm_rows, ids, VISITS, tokenizer, args.work)

    center, power = selected
    norms = head.norm(dim=-1).clamp_min(1e-6)
    weights = {"center": (center * background).half().contiguous(),
               "scale": (norms.median() / norms).pow(power).half().contiguous(),
               "visits": torch.tensor(VISITS)}
    save_file(weights, args.work / "best.safetensors")


if __name__ == "__main__":
    main()
