"""Combine ranks from isolated attention heads at one visit."""

import torch


def fuse(ranks, weights, offset, count):
    ids, inverse = ranks.flatten().unique(sorted=True, return_inverse=True)
    positions = torch.arange(1, ranks.shape[-1] + 1, dtype=torch.float64, device=ranks.device)
    contributions = torch.tensor(weights, dtype=torch.float64, device=ranks.device)[:, None] / (positions + offset)
    scores = torch.zeros(len(ids), dtype=torch.float64, device=ranks.device)
    scores.scatter_add_(0, inverse, contributions.flatten())
    order = scores.argsort(descending=True, stable=True)
    merged = ids[order[:count]]
    if len(merged) < count:
        merged = torch.cat((merged, merged[0].expand(count - len(merged))))
    return merged
