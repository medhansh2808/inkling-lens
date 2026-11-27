"""Collect reusable, single-position Inkling activation and teacher caches on NDIF."""

import argparse
import fcntl
import hashlib
import json
import sys
from pathlib import Path

from paired_tasks import make_tasks, teacher_text

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
VISITS = (11, 17, 23, 29, 35, 41)
CODA_VISITS = (17, 29, 41, 43, 44, 45, 46)
TEACHER_FORMAT = "chat-text"


def collect_features(model, inputs, addresses, teachers, baselines, block_width, coda_lenses):
    import nnsight
    import torch

    states, finals, targets, coda = [], [], [], []
    with model.session(remote=True):
        for tokens in inputs:
            with model.trace({"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}) as tracer:
                features = []
                llm = model.model.language_model
                for layer_index, run in addresses:
                    for _ in tracer.iter[run]:
                        layer = llm.layers[layer_index]
                        if run:
                            message = llm.norm(layer.inputs[0][2][0, -1, 3].float())
                        mixed = llm.norm(layer.post_attention_layernorm.input[0, -1].float())
                        active = llm.norm(layer.output[0, -1].float())
                        if not run:
                            message = torch.zeros_like(active)
                        features.append(torch.stack([active, mixed, message]).to("cpu", torch.float16))
                finals.append(model.output.logits[0, -1].float().topk(16).indices.cpu())
                states.append(torch.stack(features))
        for tokens in teachers:
            with model.trace({"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}):
                scores = model.output.logits[:, -1].float()
                values, indices = scores.topk(32)
                targets.extend(zip(indices.cpu(), values.cpu(), strict=True))
        for tokens, position, coda_addresses in baselines:
            with model.trace({"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}) as tracer:
                ranks = []
                for layer_index, run in coda_addresses:
                    for _ in tracer.iter[run]:
                        scores = coda_lenses.visit_scores(model, layer_index, position, block_width, "coda")
                        ranks.append(scores.float().topk(64).indices.cpu())
                coda.append(torch.stack(ranks))
        nnsight.save(states)
        nnsight.save(finals)
        nnsight.save(targets)
        nnsight.save(coda)
    return states, finals, targets, coda


def teacher_inputs(tokenizer, rows):
    import torch

    prompts = [teacher_text(row["teacher_input"]) for row in rows]
    unique = {prompt: i for i, prompt in enumerate(dict.fromkeys(prompts))}
    by_length = {}
    for prompt, i in unique.items():
        tokens = tokenizer.encode(prompt, add_special_tokens=False)
        by_length.setdefault(len(tokens), []).append((i, tokens))
    batches, order = [], []
    for group in by_length.values():
        for start in range(0, len(group), 8):
            indices, tokens = zip(*group[start:start + 8], strict=True)
            order.extend(indices)
            batches.append(torch.tensor(tokens))
    offsets = {i: offset for offset, i in enumerate(order)}
    return batches, [offsets[unique[prompt]] for prompt in prompts]


def teacher_values(targets, offsets, batch_size):
    import torch

    if len(targets) != batch_size:
        raise RuntimeError(f"NDIF returned {len(targets)} teacher targets, expected {batch_size}")
    indices, values = zip(*(targets[offset] for offset in offsets), strict=True)
    return {"teacher_ids": torch.stack(indices), "teacher_values": torch.stack(values)}


def save_cache(torch, path, result):
    temp = path.with_suffix(".tmp")
    torch.save(result, temp)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("train", "dev", "transfer"))
    parser.add_argument("--groups", type=int, required=True)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--batches-per-request", type=int, default=4,
                        help="Group this many cache files in one NDIF session")
    parser.add_argument("--max-new-batches", type=int)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--challenge", type=Path, required=True)
    args = parser.parse_args()
    if min(args.groups, args.batch, args.batches_per_request) < 1 or (
        args.max_new_batches is not None and args.max_new_batches < 1
    ):
        parser.error("group and batch counts must be positive")

    from transformers import AutoTokenizer

    folder = args.work / args.split
    folder.mkdir(parents=True, exist_ok=True)
    collection_lock = (folder / ".collection.lock").open("a")
    fcntl.flock(collection_lock, fcntl.LOCK_EX)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    rows = make_tasks(tokenizer, args.split, args.groups)
    manifest = {"version": 2, "visits": VISITS, "coda_visits": CODA_VISITS, "batch": args.batch,
                "rows": rows}
    payload = json.dumps(manifest, ensure_ascii=False)
    manifest_path = folder / "manifest.json"
    if manifest_path.exists() and manifest_path.read_text() != payload:
        raise ValueError(f"Settings changed for {folder}. Choose a new work directory.")
    manifest_path.write_text(payload)
    print(f"{args.split} has {len(rows)} questions in {args.groups} groups per family", flush=True)
    if args.prepare_only:
        return

    import nnsight
    import torch
    from nnsight import CONFIG, TransformersModel

    if not CONFIG.API.APIKEY:
        sys.exit("NDIF needs an API key. Set NDIF_API_KEY or use nnsight login.")
    sys.path.insert(0, str(args.challenge.resolve() / "submission"))
    import lenses as coda_lenses

    nnsight.register(coda_lenses)
    model = TransformersModel(MODEL_ID)
    config = model.config.text_config
    addresses = [coda_lenses.visit_address(config, visit) for visit in VISITS]
    coda_addresses = [coda_lenses.visit_address(config, visit) for visit in CODA_VISITS]
    manifest_digest = hashlib.sha256(payload.encode()).hexdigest()
    pending = []
    repairs = []
    for start in range(0, len(rows), args.batch):
        batch = rows[start:start + args.batch]
        destination = folder / f"{start:06d}.pt"
        if destination.exists():
            cached = torch.load(destination, weights_only=True, map_location="cpu")
            if cached["ids"] != [row["id"] for row in batch] or cached["manifest"] != manifest_digest:
                raise ValueError(f"Unexpected batch contents in {destination}")
            if args.split == "train" and cached.get("teacher_format") != TEACHER_FORMAT:
                repairs.append((destination, batch))
        else:
            pending.append((start, destination, batch))
    if args.max_new_batches is not None:
        pending = pending[:args.max_new_batches]

    for offset in range(0, len(repairs), args.batches_per_request):
        request = repairs[offset:offset + args.batches_per_request]
        rows_to_repair = [row for _, shard in request for row in shard]
        teachers, indices = teacher_inputs(tokenizer, rows_to_repair)
        print(f"train: refreshing {len(rows_to_repair)} teacher targets from {request[0][0].name}", flush=True)
        _, _, targets, _ = collect_features(model, [], addresses, teachers, [],
                                            config.n_layers_per_attn_res_block, coda_lenses)
        refreshed = teacher_values(targets, indices, sum(len(batch) for batch in teachers))
        row_offset = 0
        for destination, shard in request:
            end = row_offset + len(shard)
            cached = torch.load(destination, map_location="cpu", weights_only=True)
            cached.update({name: values[row_offset:end].clone() for name, values in refreshed.items()})
            cached["teacher_format"] = TEACHER_FORMAT
            save_cache(torch, destination, cached)
            row_offset = end

    for offset in range(0, len(pending), args.batches_per_request):
        request = pending[offset:offset + args.batches_per_request]
        batch = [row for _, _, shard in request for row in shard]
        inputs = [torch.tensor([tokenizer.encode(row["model_input"], add_special_tokens=False)]) for row in batch]
        teachers, teacher_offsets = teacher_inputs(tokenizer, batch) if args.split == "train" else ([], [])
        baselines = [(tokens, tokens.shape[-1] - 1, coda_addresses)
                     for tokens in inputs] if args.split != "train" else []
        first = request[0][0]
        print(f"{args.split}: NDIF request for {len(batch)} questions from row {first}", flush=True)
        states, finals, targets, coda = collect_features(model, inputs, addresses, teachers, baselines,
                                                          config.n_layers_per_attn_res_block, coda_lenses)
        x = torch.stack(states)
        if x.shape[:3] != (len(batch), len(VISITS), 3) or not x.isfinite().all():
            raise RuntimeError(f"Invalid states for {args.split} at {first}: {tuple(x.shape)}")
        if len(finals) != len(batch) or len(coda) != len(baselines):
            raise RuntimeError(f"Missing outputs or coda baseline for {args.split} at {first}")
        values_by_name = {"x": x, "final_ids": torch.stack(finals)}
        if teachers:
            values_by_name.update(teacher_values(targets, teacher_offsets, sum(len(batch) for batch in teachers)))
        if coda:
            values_by_name["coda"] = torch.stack(coda)

        row_offset = 0
        for start, destination, shard in request:
            end = row_offset + len(shard)
            result = {name: values[row_offset:end].clone() for name, values in values_by_name.items()}
            result.update(ids=[row["id"] for row in shard], manifest=manifest_digest)
            if teachers:
                result["teacher_format"] = TEACHER_FORMAT
            save_cache(torch, destination, result)
            row_offset = end
            print(f"{args.split}: cached {start + len(shard)}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
