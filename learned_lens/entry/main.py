"""The starter submission: read one dataset of questions with a logit lens, on NDIF.

The leaderboard starts this file once per dataset, with these environment variables set:

    DATASET_NAME   the dataset's name
    DATASET_PATH   a directory holding questions.jsonl, the questions to read (see questions.py)
    OUTPUT_DIR     where readouts.jsonl goes
    MODEL_ID       the model being read
    NDIF_API_KEY, NDIF_HOST, HF_TOKEN   your credentials; nnsight and huggingface_hub read them

For each question the lens reads the model at one token position, at up to ten layer visits of
its choosing, and reports the ten tokens it finds most likely at each. To submit your own lens:
write a function that turns the state entering a layer visit into what your lens says about it
(lenses.py), call it in the trace where ``lenses.logit_lens`` is called, and choose the visits
it reads.
"""

import os
import json
from pathlib import Path

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

import lenses
import questions

MODEL_ID = os.environ["MODEL_ID"]

# The layer visits this lens reads, the same ones for every question. The model has 24 layers,
# but layers 6-17 run three times per forward pass, so a token passes through 48 visits, numbered
# 0-47 in the order they run (lenses.visit_address). These are layer 12 in each of its three
# runs (12, 24, 36), the two visits before the last of those, and the last five. At most ten, in
# ascending order: a trace reads the model in the order the model runs.
VISITS = [12, 24, 34, 35, 36, 43, 44, 45, 46, 47]
# Environment overrides are for local ablations. The leaderboard uses this default.
METHOD = "learned"
QUESTIONS_PER_REQUEST = int(os.getenv("LOOPED_LENS_BATCH", "25"))
TOP = 10
CANDIDATES = 64  # allow room for control-token removal and spelling duplicates

VISITS = [17, 29, 41, 43, 44, 45, 46]
config = json.loads(Path(__file__).with_name("weights.json").read_text())
repository, filename = config["repository"], config["filename"]
hf_token = os.environ.get("HF_TOKEN")

assert VISITS == sorted(set(VISITS)) and len(VISITS) <= questions.MAX_LAYERS, VISITS

nnsight.register(lenses)  # the lens functions run on NDIF, so they are shipped with each request
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
items = questions.load(tokenizer)
model = TransformersModel(MODEL_ID)
block_width = model.config.text_config.n_layers_per_attn_res_block
special_ids = set(tokenizer.all_special_ids)
# Each visit as (layer, which of that layer's runs): what the trace below asks NDIF for.
addresses = [lenses.visit_address(model.config.text_config, visit) for visit in VISITS]

readouts = {}
for start in range(0, len(items), QUESTIONS_PER_REQUEST):
    batch = items[start : start + QUESTIONS_PER_REQUEST]
    inputs = [(torch.tensor([item.ids]), item.position) for item in batch]

    # One request: everything in this block runs on NDIF, one forward pass per question. Only
    # token ids per visit come back.
    best = []
    with model.session(remote=True):
        weights = lenses.fetch(repository, filename, hf_token)
        for ids, position in inputs:
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                per_visit = []
                for layer, run in addresses:
                    # A looped layer runs three times in this one forward pass; tracer.iter
                    # picks which of its runs the next read is taken from.
                    for _ in tracer.iter[run]:
                        if layer == 17 and run < 2:
                            scores = lenses.trained_scores(model, position, run, weights)
                        else:
                            scores = lenses.visit_scores(model, layer, position, block_width, "coda")
                        count = TOP if METHOD == "starter" else CANDIDATES
                        per_visit.append(scores.float().topk(min(count, scores.numel())).indices.cpu())
            best.append(per_visit)
        nnsight.save(best)

    for item, per_visit in zip(batch, best, strict=True):
        rows = []
        for visit, token_ids in zip(VISITS, per_visit, strict=True):
            ids = token_ids.tolist()
            if METHOD == "starter":
                tokens = questions.token_strings(tokenizer, ids)
            else:
                tokens = questions.clean_tokens(tokenizer, ids, special_ids)
            rows.append({"layer": visit, "tokens": tokens})
        readouts[item.id] = rows
    print(f"{questions.DATASET}: read {min(start + QUESTIONS_PER_REQUEST, len(items))} of {len(items)} questions", flush=True)

questions.write(items, readouts)
print(f"{questions.DATASET}: wrote {len(readouts)} questions at visits {VISITS}")
