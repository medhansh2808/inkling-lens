"""Select a shared schedule of at most ten visit readouts on development data."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from baseline_entry.main import VISITS
from collect_paired import MODEL_ID
from train_paired import output_tokens


class Corpus:
    def __init__(self, cache, truth, tokenizer):
        data = torch.load(cache, weights_only=True)
        metadata = {row["id"]: row for row in map(json.loads, truth.read_text().splitlines())}
        if set(data["ids"]) != set(metadata):
            raise ValueError(f"Rankings and truth differ for {truth}")
        self.rows = [metadata[item] for item in data["ids"]]
        self.truth = metadata
        ranks = data["ranks"]
        visits = data.get("visits", range(ranks.shape[1]))
        self.choices = [(visit, view) for visit in visits for view in data["views"]]
        self.tokens = output_tokens(tokenizer, ranks.flatten(1, 2), 10)
        self.ballots = np.zeros((len(self.choices), len(self.rows), 5), dtype=np.int8)
        for index, (row, views) in enumerate(zip(self.rows, self.tokens, strict=True)):
            options = [row["intermediate"], *(x for x in row["options"] if x != row["intermediate"])]
            exact = {option.strip().lower(): i for i, option in enumerate(options)}
            for choice, tokens in enumerate(views):
                first = next((exact[token.strip().lower()] for token in tokens if token.strip().lower() in exact), None)
                if first is not None:
                    self.ballots[choice, index, first] = 1
        sizes = Counter(row["family"] for row in self.rows)
        self.weights = np.array([1 / (len(sizes) * sizes[row["family"]]) for row in self.rows])

    def scores(self, ballots):
        margin = ballots[..., 0] - ballots[..., 1:].max(axis=-1)
        strict = (margin > 0) @ self.weights
        smooth = (np.clip(margin, -3, 3) / 3) @ self.weights
        return strict, smooth

    def evaluate(self, picks, name, out):
        from lens_eval import evaluate

        readouts = [{"id": row["id"], "readouts": [
            {"layer": self.choices[index][0], "tokens": tokens[index]} for index in picks]}
            for row, tokens in zip(self.rows, self.tokens, strict=True)]
        card = evaluate(readouts, name=name, model="string-match", questions=self.truth, out_dir=out)
        score = card["overall"]
        families = {key: (value["passed"], value["n"]) for key, value in card["families"].items()}
        print(f"{name}: {score['score']:.2%} family mean, {score['passed']}/{score['n']} questions; {families}",
              flush=True)


def select(corpora, baseline, beam_width):
    choices = corpora[0].choices
    if any(corpus.choices != choices for corpus in corpora):
        raise ValueError("Corpora must have the same visit views")
    reference = np.array([corpus.scores(corpus.ballots[baseline].sum(0))[0] for corpus in corpora])
    visits = np.array([visit for visit, _ in choices])
    beam = [()]
    best_key, best = -np.inf, None
    for _ in range(len(VISITS)):
        candidates = sorted({tuple(sorted((*parent, new))) for parent in beam
                             for new, visit in enumerate(visits)
                             if all(visits[current] != visit for current in parent)})
        selectors = np.array(candidates)
        values = []
        for corpus in corpora:
            strict, smooth = [], []
            for start in range(0, len(selectors), 256):
                selected = corpus.ballots[selectors[start:start + 256]].sum(axis=1)
                score, margin = corpus.scores(selected)
                strict.extend(score)
                smooth.extend(margin)
            values.append((np.array(strict), np.array(smooth)))
        exact = np.stack([strict for strict, _ in values])
        gains = exact - reference[:, None]
        smooth = np.stack([margin for _, margin in values]).mean(0)
        objective = 0.8 * gains.mean(0) + 0.2 * gains.min(0) + 0.01 * smooth - 0.001 * selectors.shape[1]
        top = np.argsort(-objective, kind="stable")[:beam_width]
        beam = [candidates[i] for i in top]
        if objective[top[0]] > best_key:
            best_key, best = objective[top[0]], beam[0]
    return list(best)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--corpus", nargs=2, metavar=("RANKS", "TRUTH"), type=Path, action="append", required=True)
    parser.add_argument("--challenge", required=True, type=Path)
    parser.add_argument("--beam-width", type=int, default=24)
    parser.add_argument("--frozen", type=Path, help="Score this existing schedule and skip fitting")
    args = parser.parse_args()
    if args.beam_width < 1:
        parser.error("--beam-width must be positive")
    sys.path.insert(0, str(args.challenge.resolve() / "final-evals"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    corpora = [Corpus(cache, truth, tokenizer) for cache, truth in args.corpus]
    choices = corpora[0].choices
    baseline = [choices.index((visit, "pre-moe")) for visit in VISITS]
    if args.frozen:
        spec = json.loads(args.frozen.read_text())
        visits = [row["visit"] for row in spec]
        if not 1 <= len(visits) <= len(VISITS) or visits != sorted(set(visits)):
            raise ValueError("A schedule needs one to ten distinct visits in execution order")
        schedule = [choices.index((row["visit"], row["view"])) for row in spec]
        for index, corpus in enumerate(corpora):
            corpus.evaluate(baseline, f"fixed-{index}", args.work / f"fixed-{index}")
            corpus.evaluate(schedule, f"frozen-{index}", args.work / f"frozen-{index}")
        return
    for index, corpus in enumerate(corpora):
        corpus.evaluate(baseline, f"fixed-dev-{index}", args.work / f"fixed-dev-{index}")
    if len(corpora) == 2:
        for index, corpus in enumerate(corpora):
            subset = select([corpus], baseline, args.beam_width)
            corpora[1 - index].evaluate(subset, f"cross-corpus-{index}", args.work / f"cross-corpus-{index}")
    schedule = select(corpora, baseline, args.beam_width)
    print("Frozen schedule", [choices[index] for index in schedule], flush=True)
    for index, corpus in enumerate(corpora):
        corpus.evaluate(schedule, f"selected-dev-{index}", args.work / f"selected-dev-{index}")
    (args.work / "schedule.json").write_text(json.dumps([
        {"visit": choices[index][0], "view": choices[index][1]} for index in schedule], indent=2) + "\n")


if __name__ == "__main__":
    main()
