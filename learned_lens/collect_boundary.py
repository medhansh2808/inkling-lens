"""Collect an NDIF pilot at a punctuation boundary inside the user message."""

import argparse
import hashlib
import json
from pathlib import Path

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

from collect_paired import MODEL_ID, TEACHER_FORMAT, VISITS, save_cache
from entry.lenses import visit_address


def encode_question(tokenizer, text):
    content = text.removesuffix("<|end_message|><|message_model|>").rstrip()
    boundary = content.rfind("?")
    if boundary == -1:
        boundary = content.rfind(".", 0, len(content) - 1)
    if boundary == -1:
        boundary = len(content) - 1
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    position = next((i for i, (start, end) in enumerate(encoded["offset_mapping"]) if start <= boundary < end), None)
    if position is None:
        raise ValueError(f"No token at punctuation boundary {boundary}")
    return encoded["input_ids"], position


def pack(tokenizer, rows):
    by_length = {}
    for i, row in enumerate(rows):
        ids, position = encode_question(tokenizer, row["model_input"])
        by_length.setdefault(len(ids), []).append((i, ids, position))
    batches, indices = [], []
    for group in by_length.values():
        for offset in range(0, len(group), 8):
            index, ids, positions = zip(*group[offset:offset + 8], strict=True)
            batches.append((torch.tensor(ids), torch.tensor(positions)))
            indices.extend(index)
    return batches, torch.tensor(indices).argsort()


def read_activations(model, inputs, addresses):
    states = []
    with model.session(remote=True):
        for tokens, positions in inputs:
            with model.trace({"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}) as tracer:
                features = []
                llm = model.model.language_model
                for layer_index, run in addresses:
                    for _ in tracer.iter[run]:
                        layer = llm.layers[layer_index]
                        if run:
                            raw = layer.inputs[0][2]
                            indices = torch.arange(raw.shape[0], device=raw.device)
                            message = llm.norm(raw[indices, positions.to(raw.device), 3].float())
                        raw = layer.post_attention_layernorm.input
                        indices = torch.arange(raw.shape[0], device=raw.device)
                        mixed = llm.norm(raw[indices, positions.to(raw.device)].float())
                        raw = layer.output
                        indices = torch.arange(raw.shape[0], device=raw.device)
                        active = llm.norm(raw[indices, positions.to(raw.device)].float())
                        if not run:
                            message = torch.zeros_like(active)
                        features.append(torch.stack([active, mixed, message], dim=1).to("cpu", torch.float16))
                states.append(torch.stack(features, dim=1))
        nnsight.save(states)
    return torch.cat(states)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("split", choices=("train", "dev"))
    parser.add_argument("--limit", required=True, type=int)
    args = parser.parse_args()
    source = args.source / args.split
    raw = (source / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    limit = args.limit
    batch_size = manifest["batch"]
    if limit < batch_size or limit % batch_size or limit > len(manifest["rows"]):
        parser.error("limit must select a whole number of cached batches")
    manifest["rows"] = rows = manifest["rows"][:limit]
    manifest["position_policy"] = "user-punctuation"
    payload = json.dumps(manifest, ensure_ascii=False).encode()
    digest = hashlib.sha256(payload).hexdigest()
    source_digest = hashlib.sha256(raw).hexdigest()
    folder = args.work / args.split
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "manifest.json"
    if manifest_path.exists() and manifest_path.read_bytes() != payload:
        raise ValueError(f"Settings changed for {folder}")

    cached = []
    for start in range(0, limit, batch_size):
        name = f"{start:06d}.pt"
        target_path = folder / name
        prior = torch.load(source / name, weights_only=True)
        if prior["manifest"] != source_digest or prior["ids"] != [r["id"] for r in rows[start:start + batch_size]]:
            raise ValueError(f"Source rows do not match {name}")
        if args.split == "train" and prior.get("teacher_format") != TEACHER_FORMAT:
            raise ValueError(f"Teacher outputs need refresh in {name}")
        if target_path.exists():
            existing = torch.load(target_path, weights_only=True)
            if existing["manifest"] != digest or existing["ids"] != prior["ids"]:
                raise ValueError(f"Unexpected cache {target_path}")
        else:
            cached.append((start, target_path, prior))
    if not cached:
        return
    manifest_path.write_bytes(payload)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = TransformersModel(MODEL_ID)
    addresses = [visit_address(model.config.text_config, visit) for visit in VISITS]
    selected = [row for start, _, _ in cached for row in rows[start:start + batch_size]]
    groups, order = pack(tokenizer, selected)
    print(f"{args.split}: collecting {len(selected)} punctuation-boundary states in {len(groups)} batched traces", flush=True)
    states = read_activations(model, groups, addresses)[order]
    if states.shape[:3] != (len(selected), len(VISITS), 3) or not states.isfinite().all():
        raise ValueError(f"Unexpected state tensor {tuple(states.shape)}")
    for i, (_, path, prior) in enumerate(cached):
        result = {key: value for key, value in prior.items() if key in {"ids", "teacher_format", "teacher_ids", "teacher_values"}}
        result.update(manifest=digest, x=states[i * batch_size:(i + 1) * batch_size].clone())
        save_cache(torch, path, result)
    print(f"{args.split}: cached {len(selected)} new questions", flush=True)


if __name__ == "__main__":
    main()
