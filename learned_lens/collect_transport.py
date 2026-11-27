"""Record Inkling's native vocabulary-head input on answer-revealing siblings."""

import argparse
import hashlib
import json
from pathlib import Path

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

from collect_paired import MODEL_ID, save_cache, teacher_inputs
from train_paired import print_accuracy, top_exact


def read_head_states(model, siblings, original_questions):
    hidden, teacher_ids, final_ids = [], [], []
    with model.session(remote=True):
        for tokens in siblings:
            with model.trace({"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}):
                hidden.append(model.lm_head.input[:, -1].to("cpu", torch.float16))
                teacher_ids.append(model.output.logits[:, -1].float().topk(32).indices.cpu())
        for tokens in original_questions:
            with model.trace({"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}):
                final_ids.append(model.output.logits[:, -1].float().topk(32).indices.cpu())
        nnsight.save(hidden)
        nnsight.save(teacher_ids)
        nnsight.save(final_ids)
    return map(torch.cat, (hidden, teacher_ids, final_ids))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train", type=int, default=252)
    parser.add_argument("--dev", type=int, default=36)
    args = parser.parse_args()

    payload = (args.source / "train" / "manifest.json").read_bytes()
    train = json.loads(payload)["rows"][:args.train]
    dev = json.loads((args.source / "dev" / "manifest.json").read_bytes())["rows"][:args.dev]
    if len(train) != args.train or len(dev) != args.dev or min(args.train, args.dev) < 1:
        parser.error("sample counts must be within the source manifests")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    sibling_batches, sibling_order = teacher_inputs(tokenizer, train)
    original_batches, original_order = teacher_inputs(tokenizer, [dict(teacher_input=row["model_input"]) for row in dev])
    print(f"NDIF transport targets for {len(train)} siblings and final answers for {len(dev)} original questions", flush=True)
    model = TransformersModel(MODEL_ID)
    states, teacher_ids, final_ids = read_head_states(model, sibling_batches, original_batches)
    states, teacher_ids, final_ids = states[sibling_order], teacher_ids[sibling_order], final_ids[original_order]
    if states.ndim != 2 or states.shape[0] != len(train) or not states.isfinite().all():
        raise ValueError(f"Invalid head states {tuple(states.shape)}")
    exact = top_exact(tokenizer, teacher_ids, train, "intermediate", "cpu")
    print_accuracy("Teacher intermediate exact top token", train, exact)
    print_accuracy("Inkling final exact top token in the text channel", dev,
                   top_exact(tokenizer, final_ids, dev, "answer", "cpu"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_cache(torch, args.output, {"ids": [row["id"] for row in train], "manifest": hashlib.sha256(payload).hexdigest(),
                                   "target": states, "teacher_correct": exact,
                                   "dev_ids": [row["id"] for row in dev], "dev_final_ids": final_ids})
    print(f"Saved {len(states)} head states to {args.output}", flush=True)


if __name__ == "__main__":
    main()
