"""Collect pre-MoE states on synthetic lookups with disjoint answer vocabularies."""

import argparse
import random
from pathlib import Path

import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

from baseline_entry.main import VISITS, visit_address
from collect_numeric import pack, read_positions
from collect_paired import MODEL_ID, save_cache
from paired_tasks import WORDS, encode_aliases, format_prompt

TRAIN_LABELS = tuple(WORDS["train"]) + tuple(
    "plum pear peach cherry lemon lime melon carrot potato tomato pumpkin "
    "oak maple pine cedar birch elm walnut ash copper iron steel zinc nickel brass "
    "wool silk cotton linen velvet clay stone sand gravel brick glass paper "
    "owl eagle hawk robin raven crow swan duck goose turkey falcon heron "
    "shark whale squid crab seal shrimp tuna salmon trout cod lobster "
    "hammer saw drill bolt screw nail needle brush rope chain belt ribbon "
    "crown ring badge pin flag coin stamp card book key box cup bowl plate".split()
)
DEV_LABELS = tuple(WORDS["dev"]) + tuple(
    "cloud snow thunder rain storm wind fog hail cliff cave hill gorge canyon glacier".split()
)
TRANSFER_LABELS = tuple(WORDS["transfer"]) + tuple(
    "mercury venus earth mars jupiter saturn neptune pluto comet meteor asteroid".split()
)
TEMPLATES = {
    "train": (
        "The guests have these badges: [{mapping}]. Badge numbers are [{codes}]. What number applies to guest {key}?",
        "Entry register: [{codes}]. Group assignments: [{mapping}]. Which entry number belongs to group {key}?",
        "The nicknames are [{mapping}]. The lockers are [{codes}]. For {key}, what locker is assigned?",
    ),
    "dev": (
        "The badge roster says [{mapping}], and the desk ledger says [{codes}]. To which desk should {key} go?",
        "There are two inventories. Storage numbers: [{codes}]. Crate labels: [{mapping}]. What is the storage number for {key}?",
    ),
    "transfer": (
        "A catalog associates [{mapping}] with symbols, and documents the room codes [{codes}]. What room code should {key} use?",
        "Locker numbers appear here: [{codes}]. Each participant is assigned a tag: [{mapping}]. Where should participant {key} put their coat?",
    ),
}


def make_rows(tokenizer, split, count):
    vocabulary = {"train": TRAIN_LABELS, "dev": DEV_LABELS, "transfer": TRANSFER_LABELS}
    labels = sorted({word for word in vocabulary[split] if encode_aliases(tokenizer, word)})
    rng = random.Random({"train": 81029, "dev": 47969, "transfer": 9257}[split])
    templates = TEMPLATES[split]
    rows = []
    for i in range(count):
        names = rng.sample("A B C D F G H J K L M N P Q R S T U V W X Y Z".split(), 5)
        options = rng.sample(labels, 5)
        codes = rng.sample(range(20, 100), 5)
        codes[1] = codes[0]
        mapping = ", ".join(f"{names[j]} = {options[j]}" for j in rng.sample(range(5), 5))
        codebook = ", ".join(f"{options[j]} = {codes[j]}" for j in rng.sample(range(5), 5))
        target = i % 2
        prompt = templates[i % len(templates)].format(mapping=mapping, codes=codebook, key=names[target])
        correct = options[target]
        rng.shuffle(options)
        rows.append({"id": f"lexical-{split}-{i:04d}", "family": "lookup",
                     "model_input": format_prompt(prompt, i % 5 != 0), "intermediate": correct,
                     "answer": str(codes[target]), "options": options})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = TransformersModel(MODEL_ID)
    addresses = [visit_address(model.config.text_config, visit) for visit in VISITS]
    args.output.mkdir(parents=True, exist_ok=True)
    for split, total in (("train", 420), ("dev", 60), ("transfer", 60)):
        rows = make_rows(tokenizer, split, total)
        for start in range(0, total, 140):
            batch = rows[start:start + 140]
            path = args.output / f"{split}-{start:04}.pt"
            if path.is_file():
                saved = torch.load(path, weights_only=True)
                if saved["rows"] != batch or saved["visits"] != list(VISITS):
                    raise ValueError(f"Existing cache does not match {path}")
                continue
            inputs, order = pack(tokenizer, batch)
            print(f"{split}: collecting {len(batch)} questions in {len(inputs)} NDIF traces", flush=True)
            states = read_positions(model, inputs, addresses)[order]
            if states.shape[:2] != (len(batch), len(VISITS)) or not states.isfinite().all():
                raise ValueError(f"Unexpected NDIF states {tuple(states.shape)}")
            save_cache(torch, path, {"rows": batch, "x": states, "visits": list(VISITS)})
            print(f"{split}: cached {start + len(batch)}/{total}", flush=True)


if __name__ == "__main__":
    main()
