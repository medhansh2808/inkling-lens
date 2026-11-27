"""Compare native coda, hard-label probes and teacher probes on paired Inkling tasks."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoTokenizer

from collect_paired import CODA_VISITS, MODEL_ID, TEACHER_FORMAT, VISITS
from paired_tasks import encode_aliases


class Translator(torch.nn.Module):
    def __init__(self, width, rank, channels):
        super().__init__()
        self.channels = channels
        self.down = torch.nn.Parameter(torch.randn(len(VISITS), len(channels), width, rank) / width**0.5)
        self.up = torch.nn.Parameter(torch.zeros(len(VISITS), rank, width))

    def forward(self, x):
        z = torch.einsum("bvcd,vcdr->bvr", x[:, :, self.channels], self.down)
        return x[:, :, 0] + torch.einsum("bvr,vrd->bvd", F.gelu(z), self.up)


def load_split(work, split, device, limit=None):
    folder = work / split
    payload = (folder / "manifest.json").read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    manifest = json.loads(payload)
    all_rows = manifest["rows"]
    rows = all_rows if limit is None else all_rows[:limit]
    if manifest["visits"] != list(VISITS) or manifest["coda_visits"] != list(CODA_VISITS):
        raise ValueError(f"Visit schedule does not match cache in {folder}")
    chunks = []
    for start in range(0, len(rows), manifest["batch"]):
        path = folder / f"{start:06d}.pt"
        chunk = torch.load(path, weights_only=True, map_location="cpu")
        expected_ids = [row["id"] for row in all_rows[start:start + manifest["batch"]]]
        if chunk["manifest"] != digest or chunk["ids"] != expected_ids:
            raise ValueError(f"Unexpected cache in {path}")
        if split == "train" and chunk.get("teacher_format") != TEACHER_FORMAT:
            raise ValueError(f"Teacher targets need refresh in {path}")
        chunks.append(chunk)
    tensors = {key: torch.cat([chunk[key] for chunk in chunks])[:len(rows)].to(device)
               for key in chunks[0] if key not in {"ids", "manifest", "teacher_format"}}
    return rows, tensors


def get_aliases(tokenizer, rows, device):
    forms = {word: encode_aliases(tokenizer, word) for row in rows for word in row["options"]}
    if any(not aliases for aliases in forms.values()):
        raise ValueError("A generated option has no single-token spelling")
    width = max(map(len, forms.values()))
    data = []
    for row in rows:
        answer = row["intermediate"]
        row_options = [answer, *(option for option in row["options"] if option != answer)]
        data.append([forms[word] + [-1] * (width - len(forms[word])) for word in row_options])
    return torch.tensor(data, device=device)


def output_tokens(tokenizer, ids, count):
    special = set(tokenizer.all_special_ids)
    decoded = {token_id: tokenizer.decode([token_id]) for token_id in set(ids.flatten().tolist())
               if token_id not in special}

    def clean(row):
        chosen = {}
        for token_id in row:
            token = decoded.get(token_id, "")
            key = token.strip().casefold()
            if key and len(token) <= 64:
                chosen.setdefault(key, token)
            if len(chosen) == count:
                break
        return list(chosen.values())

    return [[clean(ranked) for ranked in question] for question in ids.tolist()]


@torch.no_grad()
def top_ids(model, features, head, count):
    batches = []
    for batch in features.split(8):
        x = batch[:, :, 0].float() if model is None else model(batch.float())
        batches.append((x.to(head.dtype) @ head.T).float().topk(count).indices.cpu())
    return torch.cat(batches)


def evaluate(name, split, rows, ids, visits, tokenizer, work):
    from lens_eval import evaluate as challenge_evaluate

    questions = {row["id"]: {**row, "task_type": "find the intermediate concept", "rules": ""} for row in rows}
    readouts = [{"id": row["id"], "readouts": [{"layer": visit, "tokens": tokens}
                 for visit, tokens in zip(visits, ranked, strict=True)]}
                for row, ranked in zip(rows, output_tokens(tokenizer, ids, 10), strict=True)]
    out = work / "results" / name / split
    score = challenge_evaluate(readouts, name=name, model="string-match", questions=questions, out_dir=out)
    results = map(json.loads, (out / "results.jsonl").read_text().splitlines())
    outcomes = {row["id"]: row["pass"] for row in results}
    paired = {}
    for row in rows:
        if "group" in row:
            paired.setdefault(row["group"], []).append(row)
    triples = [group for group in paired.values() if len(group) == 3]
    summary = ""
    if triples:
        different_intermediate = sum(outcomes[a["id"]] and outcomes[b["id"]] for a, b, _ in triples)
        same_intermediate = sum(outcomes[a["id"]] and outcomes[c["id"]] for a, _, c in triples)
        summary = (f"; same-final pairs both right {different_intermediate}/{len(triples)}"
                   f"; same-intermediate pairs both right {same_intermediate}/{len(triples)}")
    families = {k: f"{v['passed']}/{v['n']}" for k, v in score["families"].items()}
    print(f"{name} {split}: {score['overall']['score']:.2%} macro {families}{summary}", flush=True)
    return score["overall"]["score"]


def paired_loss(scores, answer_ids, answer_mask):
    """Keep the readout sensitive to the intermediate across matched questions."""
    groups = scores.log_softmax(-1).reshape(-1, 3, *scores.shape[1:])
    indices = answer_ids.reshape(len(groups), 3, -1)
    mask = answer_mask.reshape_as(indices)

    def answer_mass(source, target):
        ids = indices[:, target, None].expand(-1, scores.shape[1], -1)
        values = groups[:, source].gather(-1, ids)
        return values.masked_fill(~mask[:, target, None], -torch.inf).logsumexp(-1)

    first = answer_mass(0, 0)
    second = answer_mass(1, 1)
    different = F.softplus(1 + answer_mass(1, 0) - first) + F.softplus(1 + answer_mass(0, 1) - second)
    same = F.smooth_l1_loss(first, answer_mass(2, 0))
    return different.mean() + same


def get_loss(model, features, head, aliases, negatives, teacher_ids, teacher_values, verified, temperature,
             paired=False):
    candidates = torch.cat([aliases.flatten(), negatives.flatten(), teacher_ids.flatten()]).unique()
    candidates = candidates[candidates >= 0]
    scores = (model(features.float()).to(head.dtype) @ head[candidates].T).float()
    option_ids = torch.searchsorted(candidates, aliases.clamp_min(0).contiguous()).clamp_max(len(candidates) - 1)
    b, v, _ = scores.shape
    option_scores = scores.gather(-1, option_ids.flatten(1)[:, None].expand(-1, v, -1))
    option_scores = option_scores.view(b, v, *option_ids.shape[1:]).masked_fill(aliases[:, None] < 0, -torch.inf)
    correct = option_scores[:, :, 0]
    vocab_loss = (scores.logsumexp(-1) - correct.logsumexp(-1)).mean()
    ranking_loss = F.softplus(1 + option_scores[:, :, 1:].amax(dim=(-1, -2)) - correct.amax(-1)).mean()
    loss = vocab_loss + ranking_loss
    if paired:
        loss = loss + 0.25 * paired_loss(scores, option_ids[:, 0], aliases[:, 0] >= 0)
    if verified.any():
        bins = torch.searchsorted(candidates, teacher_ids[verified].contiguous())
        predicted = scores[verified].gather(-1, bins[:, None].expand(-1, v, -1))
        target = (teacher_values[verified] / temperature).softmax(-1)[:, None].expand_as(predicted)
        transfer = F.kl_div((predicted / temperature).log_softmax(-1), target, reduction="none")
        loss = loss + temperature**2 * transfer.sum(-1).mean()
    return loss


def top_exact(tokenizer, ids, rows, field, device):
    tokens = output_tokens(tokenizer, ids.cpu()[:, None], 1)
    return torch.tensor([bool(pred[0]) and pred[0][0].strip().casefold() == row[field].casefold()
                         for row, pred in zip(rows, tokens, strict=True)], device=device)


def print_accuracy(title, rows, correct):
    for family in sorted({row["family"] for row in rows}):
        mask = torch.tensor([row["family"] == family for row in rows], device=correct.device)
        print(f"{title} {family}: {int((correct & mask).sum())}/{int(mask.sum())}", flush=True)


@torch.no_grad()
def legacy_ids(features, coda, head, path):
    weights = load_file(path, device=str(head.device))
    legacy_visits = (17, 29)
    indices = [VISITS.index(visit) for visit in legacy_visits]
    batches = []
    for batch in features.split(8):
        x = batch[:, indices, 0].float()
        z = torch.einsum("bvd,vdr->bvr", x, weights["down"])
        if weights["nonlinear"].item():
            z = F.gelu(z)
        adapted = x + torch.einsum("bvr,vrd->bvd", z, weights["up"])
        batches.append((adapted.to(head.dtype) @ head.T).float().topk(64).indices.cpu())
    ranks = coda.cpu().clone()
    ranks[:, [CODA_VISITS.index(visit) for visit in legacy_visits]] = torch.cat(batches)
    return ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--challenge", type=Path, required=True)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--legacy-adapter", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--comparison", choices=("coda", "hard-active", "hard-mixed", "teacher-mixed",
                                                 "teacher-paired", "all"), default="all")
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--train-limit", type=int, help="Use an initial subset of complete training triples")
    parser.add_argument("--dev-limit", type=int, help="Use an initial subset of complete dev triples")
    parser.add_argument("--skip-transfer", action="store_true", help="Run development scoring only")
    args = parser.parse_args()
    if min(args.rank, args.epochs) < 1:
        parser.error("rank and epochs must be positive")
    for limit in (args.train_limit, args.dev_limit):
        if limit is not None and (limit < 9 or limit % 3):
            parser.error("limits must contain at least 9 questions and complete triples")
    sys.path.insert(0, str(args.challenge.resolve() / "final-evals"))
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    dev_rows, dev = load_split(args.work, "dev", device, args.dev_limit)
    evaluation_sets = [(f"dev-first-{len(dev_rows)}" if args.dev_limit else "dev", dev_rows, dev)]
    if not args.skip_transfer:
        transfer_rows, transfer = load_split(args.work, "transfer", device)
        evaluation_sets.append(("transfer", transfer_rows, transfer))
    if args.comparison in {"all", "coda"}:
        for split, rows, data in evaluation_sets:
            if "final_ids" in data:
                print_accuracy(f"Inkling final token ({split})", rows,
                               top_exact(tokenizer, data["final_ids"], rows, "answer", device))
            evaluate("coda", split, rows, data["coda"].cpu(), CODA_VISITS, tokenizer, args.work)
    if args.comparison == "coda":
        return

    config = AutoConfig.from_pretrained(MODEL_ID, local_files_only=True)
    head = load_file(args.head)["weight"][:config.text_config.unpadded_vocab_size].to(
        device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
    if args.legacy_adapter:
        for split, rows, data in evaluation_sets:
            ids = legacy_ids(data["x"], data["coda"], head, args.legacy_adapter)
            evaluate("legacy", split, rows, ids, CODA_VISITS, tokenizer, args.work)
    train_rows, train = load_split(args.work, "train", device, args.train_limit)
    x, teacher_ids, teacher_values = (train[key] for key in ("x", "teacher_ids", "teacher_values"))
    if teacher_ids.min() < 0 or teacher_ids.max() >= len(head):
        raise ValueError("Teacher vocabulary and frozen head differ")
    aliases = get_aliases(tokenizer, train_rows, device)
    verified = top_exact(tokenizer, teacher_ids, train_rows, "intermediate", device)
    print_accuracy("Sibling teacher exact top token", train_rows, verified)
    negatives = top_ids(None, x, head, 48).to(device)
    variants = {"hard-active": (0,), "hard-mixed": (0, 1, 2), "teacher-mixed": (0, 1, 2),
                "teacher-paired": (0, 1, 2)}
    if len(train_rows) % 3 or any(not (a["group"] == b["group"] == c["group"])
                                 for a, b, c in zip(train_rows[::3], train_rows[1::3], train_rows[2::3], strict=True)):
        raise ValueError("Training cache must keep each three-question group together")
    names = variants if args.comparison == "all" else (args.comparison,)
    for name in names:
        torch.manual_seed(args.seed)
        model = Translator(x.shape[-1], args.rank, variants[name]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        run = f"{name}-r{args.rank}-s{args.seed}"
        if args.train_limit is not None or args.dev_limit is not None:
            run += f"-train{len(train_rows)}-dev{len(dev_rows)}"
        train_distillation = verified if name.startswith("teacher-") else torch.zeros_like(verified)
        best_score = -1
        path = args.work / "results" / run / "translator.safetensors"
        for epoch in range(1, args.epochs + 1):
            groups = torch.randperm(len(x) // 3, device=device)
            for group in groups.split(5):
                i = (3 * group[:, None] + torch.arange(3, device=device)).flatten()
                loss = get_loss(model, x[i], head, aliases[i], negatives[i], teacher_ids[i],
                                teacher_values[i], train_distillation[i], temperature=1.5,
                                paired=name == "teacher-paired")
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
            score = evaluate(run, f"dev-epoch{epoch}", dev_rows, top_ids(model, dev["x"], head, 64),
                             VISITS, tokenizer, args.work)
            if score > best_score:
                best_score = score
                state = {key: tensor.detach().cpu().contiguous() for key, tensor in model.state_dict().items()}
                state["channels"] = torch.tensor(variants[name])
                state["visits"] = torch.tensor(VISITS)
                temp = path.with_suffix(".tmp")
                save_file(state, temp)
                temp.replace(path)
        state = load_file(path)
        model.load_state_dict({key: state[key] for key in model.state_dict()})
        if not args.skip_transfer:
            evaluate(run, "transfer", transfer_rows, top_ids(model, transfer["x"], head, 64),
                     VISITS, tokenizer, args.work)


if __name__ == "__main__":
    main()
