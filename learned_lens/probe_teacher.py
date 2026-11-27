"""Compare answer prefixes on the first sibling questions using real NDIF logits."""

import argparse
import json
from pathlib import Path

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

from collect_paired import MODEL_ID
from paired_tasks import format_prompt
from train_paired import print_accuracy, top_exact


def reveal_variants(prompt):
    user_start = "<|message_user|><|content_text|>"
    user_end = "<|end_message|><|message_model|>"
    if user_start in prompt:
        prompt = prompt.split(user_start, 1)[1].removesuffix(user_end)
    chat = format_prompt(prompt, True) + "<|content_text|>"
    return {"chat-text": chat, "chat-answer": chat + "Answer:", "plain-answer": prompt + "\n\nAnswer:"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--rows", type=int, default=18)
    args = parser.parse_args()
    if args.rows < 1:
        parser.error("rows must be positive")
    rows = json.loads(args.manifest.read_text())["rows"][:args.rows]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    names = list(reveal_variants(rows[0]["teacher_input"]))
    model = TransformersModel(MODEL_ID)
    inputs = {}
    for name in names:
        inputs[name] = [torch.tensor([tokenizer.encode(reveal_variants(row["teacher_input"])[name],
                                                        add_special_tokens=False)]) for row in rows]
    ranks = {}
    print(f"NDIF answer-prefix probe for {len(rows)} questions in {len(names)} formats", flush=True)
    with model.session(remote=True):
        for name, examples in inputs.items():
            answers = []
            for tokens in examples:
                with model.trace({"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}):
                    ids = model.output.logits[0, -1].float().topk(32).indices.cpu()
                    answers.append(ids)
            ranks[name] = torch.stack(answers)
        nnsight.save(ranks)
    for name in names:
        exact = top_exact(tokenizer, ranks[name], rows, "intermediate", "cpu")
        print_accuracy(name, rows, exact)
        print(f"{name} all: {int(exact.sum())}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
