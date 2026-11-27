"""Compare the untouched starter score with same-visit readout improvements."""

import argparse
import json
import math
import sys
from pathlib import Path

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

from collect_paired import MODEL_ID
from entry.lenses import visit_address
from train_paired import output_tokens

VISITS = (12, 24, 34, 35, 36, 43, 44, 45, 46, 47)


def collect(model, inputs, addresses, block_width, sweep, writes):
    results = []
    with model.session(remote=True):
        for ids, position in inputs:
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                llm = model.model.language_model
                readouts = []
                for layer_index, run in addresses:
                    for _ in tracer.iter[run]:
                        layer = llm.layers[layer_index]
                        hidden, blocks = layer.inputs[0][:2]
                        starter = model.lm_head(llm.norm(hidden[0, position])).float()
                        if writes:
                            attention = layer.post_attention_convolution.output[0, position]
                        mixed = model.lm_head(llm.norm(layer.post_attention_layernorm.input[0, position])).float()
                        blend = torch.logaddexp(starter.log_softmax(-1) + math.log(0.8),
                                                mixed.log_softmax(-1) + math.log(0.2))
                        rankings = [starter, blend]
                        if writes:
                            expert = layer.post_mlp_convolution.output[0, position]
                            attention_scores = model.lm_head(llm.norm(attention)).float()
                            expert_scores = model.lm_head(llm.norm(expert)).float()
                            averaged = torch.logaddexp(attention_scores.log_softmax(-1),
                                                      expert_scores.log_softmax(-1)) - math.log(2)
                            mixed_prob = mixed.log_softmax(-1)
                            rankings.extend((mixed, attention_scores, expert_scores,
                                             torch.logaddexp(mixed_prob + math.log(0.65), averaged + math.log(0.35)),
                                             torch.logaddexp(mixed_prob + math.log(0.25), averaged + math.log(0.75))))
                        if sweep:
                            active = layer.output[:, position:position + 1]
                            available = blocks[:, position:position + 1]
                            if layer_index % block_width == 0:
                                available = torch.cat([available, hidden[:, position:position + 1].unsqueeze(-2)], dim=-2)
                            native = llm.final_input(available, active)[0]
                            rankings.extend((mixed, model.lm_head(llm.norm(active[0, 0])).float(),
                                             model.lm_head(llm.norm(native).to(active.dtype))[0, 0].float()))
                        readouts.append(torch.stack([ranking.topk(64).indices.cpu() for ranking in rankings]))
                results.append(torch.stack(readouts))
        nnsight.save(results)
    return torch.stack(results)


def question_position(tokenizer, text, fallback):
    boundary = text.rfind("?")
    if boundary < 0:
        return fallback
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    return next((i for i, (start, end) in enumerate(offsets) if start <= boundary < end), fallback)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("truth", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--challenge", required=True, type=Path)
    parser.add_argument("--position", choices=("provided", "question-mark"), default="provided")
    parser.add_argument("--batch", type=int, default=25)
    methods = parser.add_mutually_exclusive_group()
    methods.add_argument("--sweep", action="store_true")
    methods.add_argument("--writes", action="store_true")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("batch must be positive")

    sys.path.insert(0, str(args.challenge.resolve() / "final-evals"))
    from lens_eval import evaluate

    rows = list(map(json.loads, args.inputs.read_text().splitlines()))
    truth = {row["id"]: row for row in map(json.loads, args.truth.read_text().splitlines())}
    if set(truth) != {row["id"] for row in rows}:
        raise ValueError("Input records and answers do not match")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    inputs = []
    for row in rows:
        ids = tokenizer.encode(row["model_input"], add_special_tokens=False)
        position = row["read_position"]
        if tokenizer.decode([ids[position]]) != row["read_token"]:
            raise ValueError(f"Read token does not match in {row['id']}")
        if args.position == "question-mark":
            position = question_position(tokenizer, row["model_input"], position)
        inputs.append((torch.tensor([ids]), position))
    model = TransformersModel(MODEL_ID)
    config = model.config.text_config
    addresses = [visit_address(config, visit) for visit in VISITS]
    rankings = torch.cat([collect(model, inputs[start:start + args.batch], addresses,
                                  config.n_layers_per_attn_res_block, args.sweep, args.writes)
                          for start in range(0, len(inputs), args.batch)])
    variants = {
        "starter-raw": [[[tokenizer.decode([token]) or tokenizer.convert_ids_to_tokens(token) for token in visit]
                         for visit in example] for example in rankings[:, :, 0, :10].tolist()],
        "starter-cleaned": output_tokens(tokenizer, rankings[:, :, 0], 10),
        "starter-plus-mixed": output_tokens(tokenizer, rankings[:, :, 1], 10),
    }
    extra = []
    if args.writes:
        extra.extend(("moe-input", "attention-write", "expert-write", "moe-plus-writes-35", "moe-plus-writes-75"))
    if args.sweep:
        extra.extend(("moe-input", "active-output", "native-block-mix"))
    variants.update({name: output_tokens(tokenizer, rankings[:, :, i], 10) for i, name in enumerate(extra, 2)})
    for name, examples in variants.items():
        readouts = [{"id": row["id"], "readouts": [{"layer": visit, "tokens": tokens}
                     for visit, tokens in zip(VISITS, ranked, strict=True)]}
                    for row, ranked in zip(rows, examples, strict=True)]
        result = evaluate(readouts, name=name, model="string-match", questions=truth, out_dir=args.work / name)
        overall = result["overall"]
        print(f"{name}: {overall['score']:.2%} ({overall['passed']}/{overall['n']})", flush=True)


if __name__ == "__main__":
    main()
