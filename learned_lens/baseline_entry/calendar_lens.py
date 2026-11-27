"""Blend a calendar vocabulary readout using evidence at the current visit."""

import torch


def rank(logits, hidden, slot, artifact, count):
    x = hidden.half().float()
    device = x.device
    weights = artifact["weights"][slot].to(device=device, dtype=torch.float32)
    prediction = x @ weights + artifact["bias"][slot].to(device)
    cutoff = artifact["threshold"].item()
    strength = ((prediction[0] - cutoff) / (1 - cutoff)).clamp(0, 0.98)
    if strength <= 0:
        return None

    aliases = artifact["aliases"].to(logits.device)
    native = logits[aliases.clamp_min(0)].masked_fill(aliases < 0, -torch.inf)
    native = native.logsumexp(-1).log_softmax(-1)
    learned = (prediction[1:] / artifact["temperature"].item()).log_softmax(-1).to(logits.device)
    dates = (learned + artifact["native_weight"].item() * native).log_softmax(-1)
    strength = strength.to(logits.device)
    scores = logits.log_softmax(-1) + torch.log1p(-strength)
    primary = aliases[:, 0]
    scores[primary] = torch.logaddexp(scores[primary], dates + strength.log())
    return scores.topk(count).indices
