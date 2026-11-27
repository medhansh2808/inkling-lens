"""Train a calendar readout, then score it on different phrasings and controls."""

import argparse
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoTokenizer

from collect_paired import MODEL_ID
from fit_numeric import base_candidates, fit, load_split
from make_reference_set import DAYS, MONTHS
from paired_tasks import encode_aliases
from reference_lenses import VISITS
from train_paired import evaluate

DATES = DAYS + MONTHS
SCHEDULES = ((36, 44, 47), (24, 43, 46), (34, 45, 47))


def phase_weights(raw, bias, strength):
    kernel = torch.zeros(len(DATES), len(DATES))
    start = 0
    for size in (len(DAYS), len(MONTHS)):
        positions = torch.arange(size, dtype=torch.float32)
        difference = (positions[:, None] - positions[None, :]).abs()
        difference = torch.minimum(difference, size - difference)
        affinity = (-difference.square() / 2).softmax(-1)
        kernel[start:start + size, start:start + size] = affinity
        start += size
    mixture = (1 - strength) * torch.eye(len(DATES)) + strength * kernel
    adjusted = torch.cat((raw[..., :1].float(), raw[..., 1:].float() @ mixture), dim=-1)
    offset = torch.cat((bias[..., :1], bias[..., 1:] @ mixture), dim=-1)
    return adjusted.half().contiguous(), offset.contiguous()


def controls(root, split):
    names = ("numeric-pilot", "numeric-symbolic", "lookup-lexical") if split == "train" else ("math-contrasts",)
    inputs, kept = [], []
    for name in names:
        rows, states = load_split(root / name, split)
        mask = torch.tensor([row.get("family") != "calendar" and "calendar-" not in row["id"] for row in rows])
        selected = mask.nonzero().flatten()
        if split == "train" and len(selected) > 160:
            selected = selected[::(len(selected) + 159) // 160][:160]
        inputs.append(states[selected])
        kept.extend(rows[i] for i in selected.tolist())
    return kept, torch.cat(inputs)


def margins(packed, prediction, chosen, cutoff, temperature, native_weight):
    ids, original, native = packed
    w = ((prediction[..., :1] - cutoff) / (1 - cutoff)).clamp(0, 0.98)
    w = w * chosen[None, :, None]
    token = ((prediction[..., 1:] / temperature).log_softmax(-1) + native_weight * native).log_softmax(-1)
    prior = original + torch.log1p(-w)
    prior[..., -len(DATES):] = torch.logaddexp(prior[..., -len(DATES):], token + w.log())
    return ids.gather(-1, prior.topk(64).indices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--challenge", required=True, type=Path)
    parser.add_argument("--phase", type=float, default=0)
    args = parser.parse_args()
    if not 0 <= args.phase < 1:
        parser.error("--phase must be in [0, 1)")
    output_dir = args.work / f"phase-{args.phase:g}" if args.phase else args.work
    output_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.challenge.resolve() / "final-evals"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    cfg = AutoConfig.from_pretrained(MODEL_ID, local_files_only=True)
    embedding = load_file(args.challenge / ".leaderboard/learned/head.safetensors")["weight"]
    embedding = embedding[:cfg.text_config.unpadded_vocab_size].float()
    forms = [encode_aliases(tokenizer, date) for date in DATES]
    aliases = torch.tensor([row + [-1] * (max(map(len, forms)) - len(row)) for row in forms])

    train, states = load_split(args.work, "train")
    _, other = controls(args.root, "train")
    dev, sample = load_split(args.work, "dev")
    validation, unknown = load_split(args.work, "transfer")
    _, confound = controls(args.root, "dev")
    sets = [base_candidates(x, embedding, aliases) for x in (sample, unknown)]
    del embedding
    target = torch.zeros(len(states) + len(other), len(DATES) + 1)
    target[:len(states), 0] = 1
    target[torch.arange(len(states)), torch.tensor([DATES.index(r["intermediate"]) + 1 for r in train])] = 1
    train_x = torch.cat((states, other))
    best = evaluate("calendar-native", "dev", dev, sets[0][0].gather(-1, sets[0][1].topk(64).indices),
                    VISITS, tokenizer, output_dir)
    selected = None
    for ridge in (0.03, 0.3):
        state = fit(train_x, target, ridge)
        raw = (state["weights"] / state["scale"]).half().contiguous()
        bias = (state["bias"] - (state["center"] @ raw.float()).squeeze(1)).contiguous()
        if args.phase:
            raw, bias = phase_weights(raw, bias, args.phase)
        prediction = (sample.transpose(0, 1) @ raw.float()).transpose(0, 1) + bias
        negative = (confound.transpose(0, 1) @ raw.float()).transpose(0, 1) + bias
        for schedule in SCHEDULES:
            picked = torch.tensor([visit in schedule for visit in VISITS])
            for cutoff in (0.55, 0.65, 0.75):
                releases = (negative[:, picked, 0] >= cutoff).any(1)
                if releases.sum() > 1:
                    continue
                for temperature in (0.04, 0.08):
                    for weight in (0.0, 0.4):
                        output = margins(sets[0], prediction, picked, cutoff, temperature, weight)
                        name = f"calendar-{schedule[0]}-{ridge:g}-{cutoff:g}-{temperature:g}-{weight:g}"
                        score = evaluate(name, "dev", dev, output, VISITS, tokenizer, output_dir)
                        if score > best:
                            best = score
                            selected = raw, bias, picked, schedule, cutoff, temperature, weight
                            print(f"Best calendar development {score:.2%}; {name}; "
                                  f"{int(releases.sum())}/{len(confound)} control prompts triggered", flush=True)

    evaluate("calendar-native", "transfer", validation,
             sets[1][0].gather(-1, sets[1][1].topk(64).indices), VISITS, tokenizer, output_dir)
    if selected:
        raw, bias, picked, schedule, cutoff, temperature, weight = selected
        prediction = (unknown.transpose(0, 1) @ raw.float()).transpose(0, 1) + bias
        output = margins(sets[1], prediction, picked, cutoff, temperature, weight)
        evaluate("calendar-frozen", "transfer", validation, output, VISITS, tokenizer, output_dir)
        save_file({"weights": raw[picked].contiguous(), "bias": bias[picked].contiguous(),
                   "visits": torch.tensor(schedule), "threshold": torch.tensor(cutoff),
                   "temperature": torch.tensor(temperature), "aliases": aliases,
                   "native_weight": torch.tensor(weight)}, output_dir / "calendar.safetensors")


if __name__ == "__main__":
    main()
