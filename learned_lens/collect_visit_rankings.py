"""Collect native vocabulary ranks at every visit for offline schedule selection."""

import argparse
import json
from pathlib import Path

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

from baseline_entry.main import TOP_CANDIDATES, VISITS, load_inputs, structured_boundary, visit_address
from collect_paired import MODEL_ID, save_cache

VIEWS = ("input", "pre-moe", "output")


def batch_inputs(inputs):
    grouped = {}
    for index, (_, ids, position) in enumerate(inputs):
        grouped.setdefault(ids.shape[1], []).append((index, ids, position))
    batches, order = [], []
    for rows in grouped.values():
        for start in range(0, len(rows), 6):
            indices, ids, positions = zip(*rows[start:start + 6], strict=True)
            batches.append((torch.cat(ids), torch.tensor(positions)))
            order.extend(indices)
    return batches, torch.tensor(order).argsort()


def collect(model, batches, addresses):
    ranks = []
    with model.session(remote=True):
        for ids, positions in batches:
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                llm = model.model.language_model
                per_visit = []
                for index, run in addresses:
                    for _ in tracer.iter[run]:
                        layer = llm.layers[index]
                        input_state = layer.inputs[0][0]
                        rows = torch.arange(input_state.shape[0], device="cpu")
                        tokens = positions.cpu()
                        before = input_state[rows, tokens]
                        mixed = layer.post_attention_layernorm.input[rows, tokens].to(before.device)
                        after = layer.output[rows, tokens].to(before.device)
                        # One batched unembedding yields the three independent lens readouts.
                        logits = model.lm_head(llm.norm(torch.stack((before, mixed, after), dim=1)))
                        per_visit.append(logits.float().topk(TOP_CANDIDATES).indices.to("cpu", torch.int32))
                ranks.append(torch.stack(per_visit, dim=1))
        nnsight.save(ranks)
    return torch.cat(ranks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--schedule", type=Path, help="Collect only visits used by this schedule or the starter")
    args = parser.parse_args()
    model = TransformersModel(MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    config = model.config.text_config
    count = config.num_hidden_layers + (config.loop_layer_index_end - config.loop_layer_index_start) * (
        config.loop_num_passes - 1)
    visits = list(range(count))
    if args.schedule:
        schedule = json.loads(args.schedule.read_text())
        selected = [row["visit"] for row in schedule]
        if not 1 <= len(selected) <= 10 or selected != sorted(set(selected)) or not 0 <= selected[0] <= selected[-1] < count:
            raise ValueError("Schedule needs one to ten distinct visits in execution order")
        visits = sorted(set(VISITS).union(selected))
    addresses = [visit_address(config, visit) for visit in visits]
    items = load_inputs(tokenizer, args.inputs, structured_boundary)
    batches, order = batch_inputs(items)
    print(f"NDIF sweep for {len(items)} questions, {len(batches)} forwards, {len(visits)} visits", flush=True)
    ranks = collect(model, batches, addresses)[order]
    if ranks.shape != (len(items), len(visits), len(VIEWS), TOP_CANDIDATES):
        raise ValueError(f"Unexpected ranking shape {tuple(ranks.shape)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_cache(torch, args.output, {"ids": [item for item, _, _ in items],
                                  "visits": visits, "views": list(VIEWS), "ranks": ranks})
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
