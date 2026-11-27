"""Blend an activation-conditioned numeric readout at the current visit."""

import math

import torch


def rank(logits, hidden, visit, artifact, threshold, temperature, method, count):
    enabled = artifact.get("enabled_visits")
    if enabled is not None and not enabled[visit]:
        return logits.topk(count).indices
    device = hidden.device
    h = hidden.half().float()
    offset = artifact["offset"][visit].to(device)
    confidence = h @ artifact["gate"][visit].to(device=device, dtype=torch.float32) + offset[0]
    weight = ((confidence - threshold) / (1 - threshold)).clamp(0, 0.98)
    if weight <= 0:
        return logits.topk(count).indices

    aliases = artifact["number_aliases"].to(device)
    if artifact.get("protect_native", False):
        native_ids = logits.topk(10).indices
        if torch.isin(native_ids, aliases[aliases >= 0]).any():
            return logits.topk(count).indices
    if method != 1:
        native = logits[aliases.clamp_min(0)].masked_fill(aliases < 0, -torch.inf)
        native = native.logsumexp(-1).log_softmax(-1)
    if method != 0:
        left = artifact["left"][visit].to(device=device, dtype=torch.float32)
        right = artifact["right"][visit].to(device=device, dtype=torch.float32)
        features = h @ left
        if "bend" in artifact:
            features = torch.nn.functional.silu(features + artifact["bend"][visit].to(device))
        prediction = features @ right + offset[1:]
        values = torch.arange(1, 100, device=device)
        digits = prediction[99:109][values // 10] + prediction[109:119][values % 10]
        learned = ((prediction[:99] + 0.35 * digits) / temperature).log_softmax(-1)
    if method == 0:
        number = native
    elif method == 1:
        number = learned
    elif method == 3:
        number = (learned + 0.25 * native).log_softmax(-1)
    else:
        number = torch.logaddexp(native, learned) - math.log(2)

    scores = logits.log_softmax(-1) + torch.log1p(-weight)
    primary = aliases[:, 0]
    scores[primary] = torch.logaddexp(scores[primary], number + weight.log())
    return scores.topk(count).indices
