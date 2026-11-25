"""Replay the trained votes on dev/heldout with existing coda anchors and the official scorer."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer
from train import Adapter, ROOT, logits

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo/"experiments"))
from compare import prepare, evaluate, MODEL_ID

p = argparse.ArgumentParser()
p.add_argument("split", choices=("dev","heldout"))
p.add_argument("--device", default="cpu")
args = p.parse_args()
folder = ROOT/args.split
expected_count = int((folder/"count").read_text())
tok = AutoTokenizer.from_pretrained(MODEL_ID)
special = set(tok.all_special_ids)
s = load_file(str(ROOT/"adapter.safetensors"))
model = Adapter(s["down"].shape[1], s["down"].shape[2], bool(s.pop("nonlinear").item())).to(args.device)
model.load_state_dict(s)
head = load_file(str(ROOT/"head.safetensors"))["weight"][:200058].to(args.device, torch.float32)
base = Path(".leaderboard/experiments")/args.split/"coda/readouts.jsonl"
rows = {row["id"]: row for row in map(json.loads,base.read_text().splitlines())}
seen = set()
with torch.no_grad():
    for file in sorted(folder.glob("*.pt")):
        c = torch.load(file,weights_only=True)
        top = logits(model,c["x"].to(args.device,torch.float32),head).topk(64).indices.tolist()
        for qid, visits in zip(c["ids"], top, strict=True):
            assert qid not in seen
            seen.add(qid)
            by_visit = {r["layer"]:r for r in rows[qid]["readouts"]}
            for visit, ids in zip((17,29), visits, strict=True):
                tokens, keys = [], set()
                for idx in ids:
                    t = tok.decode([idx]) or tok.convert_ids_to_tokens(idx)
                    key = t.strip().casefold()
                    if idx not in special and key and key not in keys and len(t)<=64:
                        tokens.append(t)
                        keys.add(key)
                        if len(tokens)==10:
                            break
                by_visit[visit]["tokens"] = tokens
assert seen == set(rows) and len(seen) == expected_count
with tempfile.TemporaryDirectory() as tmp:
    truth = prepare(args.split,24,Path(tmp))
card = evaluate(list(rows.values()),name="learned",model="string-match",questions=truth,out_dir=folder/"votes")
print(card["overall"])
for family, scores in card["families"].items():
    print(family, scores["passed"], "/", scores["n"])
