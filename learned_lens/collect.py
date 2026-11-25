"""Cache 2 last-position vectors per independently authored prompt. Resume by chunk."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import nnsight
import torch
from transformers import AutoTokenizer
from nnsight import TransformersModel
from prompts import groups

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from compare import MODEL_ID, prepare


def dataset(split, n, tok, root):
    if split in ("dev", "heldout"):
        original = prepare(split, 24, root / "inputs")
        return [(q["id"], q["model_input"], q["intermediate"], q["family"]) for q in original.values()]
    rows = []
    for i, (g, prompt, target) in enumerate(groups(split, n)):
        if (g // 8) % 2:
            prompt = ("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
                      f"<|message_user|><|content_text|>{prompt}<|end_message|><|message_model|>")
        rows.append((f"{split}-{g}-{i}", prompt, target, "lookup" if g % 2 == 0 else "arithmetic"))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("train","validation","dev","heldout"))
    p.add_argument("--groups", type=int, default=80)
    p.add_argument("--batch", type=int, default=20)
    args = p.parse_args()
    if min(args.groups, args.batch) < 1:
        p.error("group and batch counts must be positive")
    root = ROOT / ".leaderboard/learned" / args.split
    root.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    rows = dataset(args.split, args.groups, tok, root)
    model = TransformersModel(MODEL_ID)
    for start in range(0, len(rows), args.batch):
        batch = rows[start:start+args.batch]
        out = root / f"{start:06}.pt"
        digest = hashlib.sha256(json.dumps(batch).encode()).hexdigest()
        if out.exists():
            if torch.load(out, weights_only=True)["digest"] != digest:
                raise ValueError(f"Cache settings changed at {out}; use the original batch size")
            continue
        ids = [torch.tensor([tok.encode(q[1], add_special_tokens=False)]) for q in batch]
        labels = []
        for _, _, word, _ in batch:
            variants = {word, word.lower(), word.title()}
            aliases = {seq[0] for w in variants for prefix in ("", " ")
                       if len(seq := tok.encode(prefix+w, add_special_tokens=False)) == 1}
            if not aliases:
                raise ValueError(f"No single token for {word}")
            labels.append(sorted(aliases))
        states = []
        with model.session(remote=True):
            for tokens in ids:
                with model.trace({"input_ids":tokens, "attention_mask":torch.ones_like(tokens)}) as tracer:
                    features = []
                    for run in (0, 1):
                        for _ in tracer.iter[run]:
                            llm = model.model.language_model
                            h = llm.layers[17].output[0, -1]
                            features.append(llm.norm(h).detach().to(dtype=torch.float16, device="cpu"))
                    states.append(torch.stack(features))
            nnsight.save(states)
        x = torch.stack(states)
        if x.shape[:2] != (len(batch), 2) or not x.isfinite().all():
            raise RuntimeError(f"Invalid activation batch at {start}")
        tmp = out.with_suffix(".tmp")
        torch.save(dict(x=x, labels=labels, ids=[q[0] for q in batch], family=[q[3] for q in batch],
                        digest=digest), tmp)
        os.replace(tmp, out)
        print(f"{args.split}: {start+len(batch)}/{len(rows)}", flush=True)
    (root / "count").write_text(str(len(rows)))


if __name__ == "__main__":
    main()
