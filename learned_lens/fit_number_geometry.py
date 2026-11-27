"""Test a shared numeric code in Inkling states using contrastive arithmetic pairs."""

import argparse
import math
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoTokenizer

from collect_paired import MODEL_ID
from fit_math_contrasts import fit
from fit_numeric import base_candidates, blended_readouts, load_split, predict
from reference_lenses import VISITS
from train_paired import evaluate


def numeral_code():
    values = torch.arange(1, 100, dtype=torch.float32)
    units = 2 * math.pi * values / 10
    decades = 2 * math.pi * (values // 10) / 10
    return torch.stack((values / 100, torch.log1p(values) / math.log(100),
                        units.sin(), units.cos(), decades.sin(), decades.cos()), dim=1)


def scores(posterior, code, gain, native, temper, native_weight):
    distance = (posterior.unsqueeze(-2) - code).square()
    z = -(distance[..., :2].sum(-1) + gain * distance[..., 2:].sum(-1)) / temper
    return (z + native_weight * native).log_softmax(-1)


def mix(ids, baseline, numeric, confidence, cutoff):
    weight = ((confidence[..., None] - cutoff) / (1 - cutoff)).clamp(0, 0.98)
    result = baseline + torch.log1p(-weight)
    result[..., -99:] = torch.logaddexp(result[..., -99:], numeric + weight.log())
    return ids.gather(-1, result.topk(64).indices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--challenge", required=True, type=Path)
    parser.add_argument("--gate", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.challenge.resolve() / "final-evals"))
    train, features = load_split(args.work, "train")
    dev, inputs = load_split(args.work, "dev")
    code = numeral_code()
    target = code[torch.tensor([int(row["intermediate"]) - 1 for row in train])]
    anchor = load_file(args.gate)
    if anchor["visits"].tolist() != list(VISITS):
        raise ValueError("Gate does not match the visit schedule")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    config = AutoConfig.from_pretrained(MODEL_ID, local_files_only=True)
    head = load_file(args.challenge / ".leaderboard/learned/head.safetensors")["weight"]
    ids, baseline, native = base_candidates(inputs, head[:config.text_config.unpadded_vocab_size].float(),
                                            anchor["number_aliases"])
    del head
    cutoff = anchor["threshold"].item()
    methods = ("native", "learned", "hybrid", "product")
    controls = predict(anchor, inputs)
    old = blended_readouts(ids, baseline, native, controls, cutoff, anchor["temperature"].item(),
                            methods[anchor["method"].item()])
    best = evaluate("geometry-reference", "dev", dev, old, VISITS, tokenizer, args.work)
    for ridge in (0.03, 0.3):
        for pairs in (0, 1.0):
            state = fit(features, target, ridge, pairs)
            projection = (state["weights"] / state["scale"]).half().contiguous()
            bias = (state["bias"] - (state["center"] @ projection.float()).squeeze(1)).contiguous()
            posterior = (inputs.transpose(0, 1) @ projection.float()).transpose(0, 1) + bias
            for gain in (0.015, 0.05, 0.15):
                for temp in (0.01, 0.04):
                    for native_weight in (0.0, 0.3):
                        numeric = scores(posterior, code, gain, native, temp, native_weight)
                        ranks = mix(ids, baseline, numeric, controls[..., 0], cutoff)
                        name = f"geometry-{ridge:g}-{pairs:g}-{gain:g}-{temp:g}-{native_weight:g}"
                        value = evaluate(name, "dev", dev, ranks, VISITS, tokenizer, args.work)
                        if value > best:
                            best = value
                            output = args.work / "geometry.safetensors"
                            temp_file = output.with_suffix(".tmp")
                            artifact = {key: anchor[key] for key in ("visits", "threshold", "number_aliases", "gate")}
                            artifact.update(projection=projection, bias=bias, code=code,
                                            gate_bias=anchor["offset"][:, 0].contiguous(),
                                            geometry=torch.tensor((gain, temp, native_weight)))
                            save_file(artifact, temp_file)
                            temp_file.replace(output)
                            print(f"Best numeric geometry {value:.2%}: {name}", flush=True)


if __name__ == "__main__":
    main()
