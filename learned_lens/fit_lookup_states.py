"""Learn a contrastive correction to Inkling's native vocabulary scores."""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoTokenizer

from collect_paired import MODEL_ID
from fit_numeric import load_split
from paired_tasks import encode_aliases
from reference_lenses import VISITS
from train_paired import evaluate


def training_negatives(states, head, option_ids, count):
    scores, indices = [], []
    for x, options in zip(states.split(6), option_ids.split(6), strict=True):
        logits = x @ head.T
        logits.scatter_(2, options[:, None].expand(-1, x.shape[1], -1), -torch.inf)
        ranked = logits.topk(count)
        scores.append(ranked.values.transpose(0, 1))
        indices.append(ranked.indices.transpose(0, 1))
    return torch.cat(scores, dim=1), torch.cat(indices, dim=1)


def fit(rows, states, tokenizer, head, rank, negatives=None):
    aliases = {label: encode_aliases(tokenizer, label) for row in rows for label in row["options"]}
    token_ids = sorted({token for options in aliases.values() for token in options})
    token_weights = head[token_ids]
    _, _, vt = torch.linalg.svd(token_weights - token_weights.mean(0), full_matrices=False)
    basis = vt[:rank].T.contiguous()
    option_ids = torch.tensor([[aliases[label][0] for label in row["options"]] for row in rows])
    gold = torch.tensor([row["options"].index(row["intermediate"]) for row in rows])
    options = head[option_ids]
    prototypes = options @ basis

    source = states.transpose(0, 1).contiguous()
    center = source.mean(1, keepdim=True)
    centered = source - center
    scale = centered.square().mean((1, 2), keepdim=True).sqrt().clamp_min(1e-5)
    features = centered / scale
    native = torch.einsum("vnd,nkd->vnk", source, options)
    weights = torch.zeros(len(VISITS), features.shape[-1], rank, requires_grad=True)
    prior = torch.zeros(len(VISITS), 1, rank, requires_grad=negatives is not None)
    optimizer = torch.optim.AdamW([weights, prior], lr=0.008, weight_decay=0.1)
    if negatives is not None:
        negative_scores, negative_ids = negatives
        negative_prototypes = head[negative_ids] @ basis
    targets = gold.repeat(len(VISITS))
    for _ in range(120):
        optimizer.zero_grad(set_to_none=True)
        projected = features @ weights + prior
        correction = torch.einsum("vnr,nkr->vnk", projected, prototypes)
        adjusted = native + correction
        loss = F.cross_entropy(adjusted.flatten(0, 1), targets)
        if negatives is not None:
            hard = negative_scores + torch.einsum("vnr,vnkr->vnk", projected, negative_prototypes)
            full = torch.cat((adjusted, hard), dim=-1)
            # Preserve option ranking while making the target competitive with native continuations.
            loss = 0.35 * loss + 0.65 * F.cross_entropy(full.flatten(0, 1), targets)
        loss = loss + 0.015 * projected.square().sum(-1).mean()
        loss.backward()
        optimizer.step()
    delta = (weights.detach() / scale) @ basis.T
    bias = prior.detach() @ basis.T - center @ delta
    return weights.detach() / scale, basis, bias


def readouts(states, head, correction, scales):
    left, right, bias = correction
    vocabulary_scores = right.T @ head.T
    vocabulary_bias = bias @ head.T
    ranked = {weight: [] for weight in scales}
    for batch in states.split(6):
        raw = batch.transpose(0, 1).contiguous()
        baseline = raw @ head.T
        residual = (raw @ left) @ vocabulary_scores + vocabulary_bias
        for scale in scales:
            scores = baseline if scale == 0 else baseline + scale * residual
            ranked[scale].append(scores.topk(64).indices.transpose(0, 1))
    return {weight: torch.cat(parts) for weight, parts in ranked.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--challenge", required=True, type=Path)
    parser.add_argument("--surface", action="store_true", help="Train against top unrestricted vocabulary negatives")
    args = parser.parse_args()
    sys.path.insert(0, str(args.challenge.resolve() / "final-evals"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    config = AutoConfig.from_pretrained(MODEL_ID, local_files_only=True)
    path = args.challenge / ".leaderboard/learned/head.safetensors"
    head = load_file(path)["weight"][:config.text_config.unpadded_vocab_size].float()
    train_rows, train = load_split(args.work, "train")
    dev_rows, dev = load_split(args.work, "dev")
    transfer_rows, transfer = load_split(args.work, "transfer")
    negatives = None
    if args.surface:
        aliases = {word: encode_aliases(tokenizer, word) for row in train_rows for word in row["options"]}
        ids = [[token for word in row["options"] for token in aliases[word]] for row in train_rows]
        width = max(map(len, ids))
        options = torch.tensor([tokens + [tokens[0]] * (width - len(tokens)) for tokens in ids])
        negatives = training_negatives(train, head, options, 16)
    prefix = "surface" if args.surface else "contrastive"
    best = (-1.0, None, None)
    for rank in (16, 32, 64):
        state = fit(train_rows, train, tokenizer, head, rank, negatives)
        for scale, ids in readouts(dev, head, state, (0, 0.25, 0.5, 1, 2)).items():
            name = f"{prefix}-rank{rank}-weight{scale:g}"
            score = evaluate(name, "dev", dev_rows, ids, VISITS, tokenizer, args.work)
            if score > best[0]:
                best = (score, state, scale)
    score, state, scale = best
    print(f"Selected development correction: {score:.2%} at weight {scale:g}", flush=True)
    scales = (0, scale) if scale else (0,)
    for weight, ids in readouts(transfer, head, state, scales).items():
        name = f"{prefix}-frozen-weight{weight:g}" if args.surface else f"frozen-weight{weight:g}"
        evaluate(name, "transfer", transfer_rows, ids, VISITS, tokenizer, args.work)
    if scale:
        left, right, bias = state
        filename = "lookup-surface.safetensors" if args.surface else "lookup-residual.safetensors"
        save_file({"left": left.contiguous(), "right": right.contiguous(), "bias": bias.contiguous(),
                   "scale": torch.tensor(scale), "visits": torch.tensor(VISITS)},
                  args.work / filename)


if __name__ == "__main__":
    main()
