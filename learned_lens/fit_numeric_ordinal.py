"""Train an ordinal numeric readout with a compact nonlinear projection."""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoTokenizer

from collect_paired import MODEL_ID
from fit_numeric import base_candidates, blended_readouts, load_split, predict, training_targets
from reference_lenses import VISITS
from train_paired import evaluate


def fit(states, values, anchor, rank, use_ordinal):
    generator = torch.Generator().manual_seed(89271)
    order = torch.randperm(len(states), generator=generator)
    validation_size = len(states) // 6
    train, validation = order[validation_size:], order[:validation_size]
    states = states.transpose(0, 1).contiguous()
    center = states[:, train].mean(1, keepdim=True)
    centered = states - center
    scale = centered[:, train].square().mean((1, 2), keepdim=True).sqrt().clamp_min(1e-5)
    features = centered / scale
    width = features.shape[-1]
    left = (torch.randn(len(VISITS), width, rank, generator=generator) / width ** 0.5).requires_grad_()
    bend = torch.zeros(len(VISITS), 1, rank, requires_grad=True)
    right = (0.045 * torch.randn(len(VISITS), rank, 119, generator=generator)).requires_grad_()
    bias = torch.zeros(len(VISITS), 1, 119, requires_grad=True)
    optimizer = torch.optim.AdamW((left, bend, right, bias), lr=0.003, weight_decay=0.12)
    numbers = torch.arange(1, 100)
    classes = values - 1
    close = (-(values[:, None] - numbers).abs().float() / 1.5).softmax(-1)

    def loss(indices):
        projected = F.silu(features[:, indices] @ left + bend)
        scores = projected @ right + bias
        tens, ones = scores[..., 99:109], scores[..., 109:]
        number_scores = scores[..., :99] + 0.35 * (tens[..., numbers // 10] + ones[..., numbers % 10])
        targets = classes[indices].expand(len(VISITS), -1)
        primary = F.cross_entropy(number_scores.flatten(0, 1), targets.flatten())
        if use_ordinal:
            nearby = -(number_scores.log_softmax(-1) * close[indices]).sum(-1).mean()
            primary = 0.75 * primary + 0.25 * nearby
        digits = (F.cross_entropy(tens.flatten(0, 1), ((targets + 1) // 10).flatten()) +
                  F.cross_entropy(ones.flatten(0, 1), ((targets + 1) % 10).flatten()))
        return primary + 0.2 * digits + 0.003 * projected.square().mean()

    best_loss, snapshot = float("inf"), None
    for _ in range(22):
        for batch in train[torch.randperm(len(train), generator=generator)].split(64):
            optimizer.zero_grad(set_to_none=True)
            loss(batch).backward()
            optimizer.step()
        with torch.no_grad():
            val = loss(validation).item()
            if val < best_loss:
                best_loss = val
                snapshot = [p.detach().clone() for p in (left, bend, right, bias)]
    if snapshot is None:
        raise ValueError("Numeric readout did not produce a finite validation loss")
    left_fit, bend_fit, right_fit, bias_fit = snapshot
    first = (left_fit / scale).half().contiguous()
    shifted = (bend_fit - center @ first.float()).squeeze(1).contiguous()
    return {**anchor, "left": first, "right": right_fit.half().contiguous(), "bend": shifted,
            "offset": torch.cat((anchor["offset"][:, :1], bias_fit.squeeze(1)), dim=1).contiguous()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--challenge", required=True, type=Path)
    parser.add_argument("--gate", required=True, type=Path)
    parser.add_argument("--dev", required=True, type=Path)
    parser.add_argument("--train", type=Path, action="append", required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.challenge.resolve() / "final-evals"))
    args.work.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    config = AutoConfig.from_pretrained(MODEL_ID, local_files_only=True)
    head_path = args.challenge / ".leaderboard/learned/head.safetensors"
    head = load_file(head_path)["weight"][:config.text_config.unpadded_vocab_size].float()
    dev_rows, dev = load_split(args.dev, "dev")
    anchor = load_file(args.gate)
    if anchor["visits"].tolist() != list(VISITS):
        raise ValueError("Numeric gate has a different visit schedule")
    ids, base, native = base_candidates(dev, head, anchor["number_aliases"])
    del head
    train_parts = [load_split(path, "train") for path in args.train]
    training = [row for rows, _ in train_parts for row in rows]
    if len({row["id"] for row in training}) != len(training):
        raise ValueError("Duplicate training records")
    is_number = training_targets(training)[:, 0].bool()
    states = torch.cat([x for _, x in train_parts])[is_number]
    values = torch.tensor([int(row["intermediate"]) for row, ok in zip(training, is_number, strict=True) if ok])
    print(f"Training on {len(values)} numeric activation examples", flush=True)
    best = evaluate("original-numeric", "dev", dev_rows,
                    blended_readouts(ids, base, native, predict(anchor, dev),
                                     anchor["threshold"].item(), anchor["temperature"].item(),
                                     ("native", "learned", "hybrid", "product")[anchor["method"].item()]),
                    VISITS, tokenizer, args.work)
    for ordinal in (False, True):
        state = fit(states, values, anchor, rank=12, use_ordinal=ordinal)
        prediction = predict(state, dev)
        for temperature in (0.6, 1.2, 2.0):
            for method in ("learned", "product"):
                for threshold in (anchor["threshold"].item(), 0.75):
                    name = f"ordinal{int(ordinal)}-{method}-temp{temperature}-gate{threshold:.2f}"
                    scores = blended_readouts(ids, base, native, prediction, threshold, temperature, method)
                    score = evaluate(name, "dev", dev_rows, scores, VISITS, tokenizer, args.work)
                    if score > best:
                        best = score
                        state.update(temperature=torch.tensor(temperature), threshold=torch.tensor(threshold),
                                     method=torch.tensor(1 if method == "learned" else 3))
                        output = args.work / "ordinal.safetensors"
                        temp = output.with_suffix(".tmp")
                        save_file(state, temp)
                        temp.replace(output)
                        print(f"Best ordinal decoder {score:.2%}: {name}", flush=True)


if __name__ == "__main__":
    main()
