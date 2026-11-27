"""Read Inkling's pre-MoE state at one punctuation-selected token on NDIF."""

import json
import os
from pathlib import Path

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

VISITS = (12, 24, 34, 35, 36, 43, 44, 45, 46, 47)
QUESTIONS_PER_REQUEST = 25
TOP_CANDIDATES = 64
TOP_TOKENS = 10


def visit_address(config, visit):
    start = config.loop_layer_index_start
    width = config.loop_layer_index_end - start
    passes = config.loop_num_passes
    if visit < start:
        return visit, 0
    if visit < start + width * passes:
        return start + (visit - start) % width, (visit - start) // width
    return visit - width * (passes - 1), 0


def question_boundary(prompt):
    return prompt.rfind("?")


def structured_boundary(prompt, *, keep_fallback=False):
    content = prompt.removesuffix("<|end_message|><|message_model|>").rstrip()
    question = content.rfind("?")
    before_question = content[:question] if question >= 0 else content
    closing_parenthesis = before_question.rfind(")")
    if closing_parenthesis > 0 and "(" in before_question[:closing_parenthesis]:
        return closing_parenthesis
    if question >= 0:
        return question
    bracket = content.find("[")
    comma = content.rfind(",", 0, bracket) if bracket >= 0 else -1
    if comma >= 0:
        return comma
    if keep_fallback and content.count(". ") > 1:
        return -1
    period = content.rfind(".", 0, len(content) - 1)
    return period if period >= 0 else len(content) - 1


def structured_with_fallback(prompt):
    return structured_boundary(prompt, keep_fallback=True)


def token_position(offsets, boundary, fallback):
    if boundary < 0:
        return fallback
    return next((i for i, (start, end) in enumerate(offsets) if start <= boundary < end), fallback)


def load_inputs(tokenizer, path, boundary_rule=question_boundary):
    questions = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        prompt = row["model_input"]
        encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded["input_ids"]
        position = row["read_position"]
        if tokenizer.decode([ids[position]]) != row["read_token"]:
            raise ValueError(f"Read token does not match in {row['id']}")
        position = token_position(encoded["offset_mapping"], boundary_rule(prompt), position)
        questions.append((row["id"], torch.tensor([ids]), position))
    return questions


def provided_positions(path):
    rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return {row["id"]: row["read_position"] for row in rows}


def read_batch(model, inputs, addresses, numeric, artifact, threshold, temperature, method, *,
               compare_native=False, starter_positions=None, lookup=None, compare_lookup=False,
               position_gate=None, endpoints=None, calendar=None, compare_calendar=False):
    if sum((compare_native, compare_lookup, compare_calendar)) > 1:
        raise ValueError("Compare one decoder at a time")
    if position_gate is not None and (endpoints is None or len(endpoints) != len(inputs)):
        raise ValueError("A position gate needs the provided position for each input")
    if lookup is not None:
        lookup_index, heads, direction, offset, cutoff, fusion, weights, rank_offset, native_weight = lookup
        config = model.config.text_config
        head_width = config.head_dim
        if max(heads) >= config.num_attention_heads:
            raise ValueError("Lookup head is outside the model's attention width")
    if calendar is not None:
        date_module, date_slots, date_artifact = calendar
    rankings = []
    with model.session(remote=True):
        for index, (ids, position) in enumerate(inputs):
            starter_position = None if starter_positions is None else starter_positions[index]
            endpoint = None if endpoints is None else endpoints[index]
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                llm = model.model.language_model
                per_visit = []
                for visit, (layer, run) in enumerate(addresses):
                    for _ in tracer.iter[run]:
                        current = llm.layers[layer]
                        if starter_position is not None:
                            starter_hidden = current.inputs[0][0][0, starter_position]
                            starter_scores = model.lm_head(llm.norm(starter_hidden)).float()
                        if lookup is not None and visit == lookup_index:
                            projection = current.self_attn.o_proj.linear
                            attention_write = projection.input
                        raw = current.post_attention_layernorm.input
                        hidden = llm.norm(raw[0, position])
                        if visit == 0 and position_gate is not None and endpoint != position:
                            router, gate_bias, gate_cutoff = position_gate
                            gate = router.to(device=hidden.device, dtype=torch.float32)
                            confidence = hidden.half().float() @ gate + gate_bias
                            if confidence >= gate_cutoff:
                                position = endpoint
                                hidden = llm.norm(raw[0, position])
                        scores = model.lm_head(hidden).float()
                        if artifact is None:
                            indices = scores.topk(TOP_CANDIDATES).indices
                        else:
                            indices = numeric.rank(scores, hidden, visit, artifact, threshold, temperature, method,
                                                   TOP_CANDIDATES)
                        if compare_lookup:
                            baseline = indices
                        if lookup is not None and visit == lookup_index:
                            weight = direction.to(device=hidden.device, dtype=torch.float32)
                            confidence = hidden.half().float() @ weight + offset
                            if confidence >= cutoff:
                                attention = attention_write[0, position]
                                masked = attention.new_zeros((len(heads), attention.shape[0]))
                                for channel, head in enumerate(heads):
                                    start = head * head_width
                                    stop = start + head_width
                                    masked[channel, start:stop] = attention[start:stop]
                                copy_scores = model.lm_head(llm.norm(projection(masked))).float()
                                if fusion is None:
                                    indices = copy_scores[0].topk(TOP_CANDIDATES).indices
                                else:
                                    candidates = copy_scores.topk(32).indices
                                    contributions = weights
                                    if native_weight:
                                        native = scores.topk(32).indices.to(candidates.device)
                                        candidates = torch.cat((native.unsqueeze(0), candidates))
                                        contributions = (native_weight, *weights)
                                    indices = fusion.fuse(candidates, contributions, rank_offset, TOP_CANDIDATES)
                        if compare_calendar:
                            baseline = indices
                        if calendar is not None and visit in date_slots:
                            adjusted = date_module.rank(scores, hidden, date_slots[visit], date_artifact,
                                                        TOP_CANDIDATES)
                            if adjusted is not None:
                                indices = adjusted
                        if compare_lookup:
                            indices = torch.stack((baseline, indices))
                        if compare_calendar:
                            indices = torch.stack((baseline, indices))
                        if compare_native:
                            indices = torch.stack((scores.topk(TOP_CANDIDATES).indices, indices))
                        if starter_position is not None:
                            starter = starter_scores.topk(TOP_CANDIDATES).indices.to(indices.device)
                            indices = torch.cat((indices, starter.unsqueeze(0)))
                        per_visit.append(indices.cpu())
                rankings.append(torch.stack(per_visit))
        nnsight.save(rankings)
    return rankings


def load_numeric(path=None):
    if path is None:
        path = Path(__file__).with_name("numeric.safetensors")
    if not path.is_file():
        return None, None, None, None, None
    import numeric
    from safetensors.torch import load_file

    artifact = load_file(path)
    if artifact.pop("visits").tolist() != list(VISITS):
        raise ValueError("Numeric weights do not match the visit schedule")
    threshold = artifact.pop("threshold").item()
    temperature = artifact.pop("temperature").item()
    method = artifact.pop("method").item()
    if not 0 <= threshold < 1 or temperature <= 0 or method not in (0, 1, 2, 3):
        raise ValueError("Invalid numeric decoder parameters")
    nnsight.register(numeric)
    return numeric, artifact, threshold, temperature, method


def load_lookup(path=None):
    if path is None:
        path = Path(__file__).with_name("lookup.safetensors")
    if not path.is_file():
        return None
    from safetensors.torch import load_file

    artifact = load_file(path)
    visit = artifact["visit"].item()
    heads = tuple(artifact["heads"].tolist()) if "heads" in artifact else (artifact["head"].item(),)
    if visit not in VISITS or not heads or min(heads) < 0 or len(set(heads)) != len(heads):
        raise ValueError("Lookup gate has an invalid visit or attention head")
    fusion, weights, rank_offset = None, (), 0
    native_weight = artifact["native_weight"].item() if "native_weight" in artifact else 0.0
    if not 0 <= native_weight <= 4 or (native_weight and len(heads) == 1):
        raise ValueError("Invalid native attention blend")
    if len(heads) > 1:
        import attention

        weights = tuple(artifact["weights"].tolist())
        rank_offset = artifact["rank_offset"].item()
        if len(weights) != len(heads) or min(weights) <= 0 or rank_offset < 0:
            raise ValueError("Invalid attention fusion parameters")
        nnsight.register(attention)
        fusion = attention
    return (VISITS.index(visit), heads, artifact["direction"], artifact["offset"].item(),
            artifact["cutoff"].item(), fusion, weights, rank_offset, native_weight)


def load_position_gate(path=None):
    if path is None:
        path = Path(__file__).with_name("position-gate.safetensors")
    if not path.is_file():
        return None
    from safetensors.torch import load_file

    artifact = load_file(path)
    direction = artifact["direction"]
    cutoff = artifact["cutoff"].item()
    if direction.ndim != 1 or not 0 <= cutoff <= 1:
        raise ValueError("Invalid position gate")
    return direction, artifact["bias"].item(), cutoff


def load_calendar(path=None):
    if path is None:
        path = Path(__file__).with_name("calendar.safetensors")
    if not path.is_file():
        return None
    import calendar_lens
    from safetensors.torch import load_file

    artifact = load_file(path)
    visits = artifact.pop("visits").tolist()
    if visits != sorted(set(visits)) or not visits or any(visit not in VISITS for visit in visits):
        raise ValueError("Invalid calendar visit schedule")
    count = len(artifact["aliases"])
    rows = len(visits)
    if artifact["weights"].ndim != 3 or artifact["weights"].shape[::2] != (rows, count + 1):
        raise ValueError("Invalid calendar weights")
    if artifact["bias"].shape != (rows, count + 1) or not 0 <= artifact["threshold"].item() < 1:
        raise ValueError("Invalid calendar gate parameters")
    if artifact["temperature"].item() <= 0:
        raise ValueError("Invalid calendar temperature")
    nnsight.register(calendar_lens)
    return calendar_lens, {VISITS.index(visit): slot for slot, visit in enumerate(visits)}, artifact


def clean(tokenizer, candidates, special):
    tokens = {}
    for token_id in candidates.tolist():
        if token_id not in special:
            token = tokenizer.decode([token_id])
            key = token.strip().casefold()
            if key and len(token) <= 64:
                tokens.setdefault(key, token)
        if len(tokens) == TOP_TOKENS:
            break
    return list(tokens.values())


def main(boundary_rule=question_boundary):
    model_id = os.environ["MODEL_ID"]
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    path = Path(os.environ["DATASET_PATH"]) / "questions.jsonl"
    inputs = load_inputs(tokenizer, path, boundary_rule)
    model = TransformersModel(model_id)
    addresses = [visit_address(model.config.text_config, visit) for visit in VISITS]
    special = set(tokenizer.all_special_ids)
    numeric = load_numeric()
    lookup = load_lookup()
    calendar = load_calendar()
    position_gate = load_position_gate()
    provided = provided_positions(path) if position_gate else {}
    output = Path(os.environ["OUTPUT_DIR"]) / "readouts.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as stream:
        for start in range(0, len(inputs), QUESTIONS_PER_REQUEST):
            batch = inputs[start:start + QUESTIONS_PER_REQUEST]
            endpoints = [provided[item] for item, _, _ in batch] if position_gate else None
            rankings = read_batch(model, [(ids, position) for _, ids, position in batch], addresses, *numeric,
                                  lookup=lookup, position_gate=position_gate, endpoints=endpoints,
                                  calendar=calendar)
            for (item_id, _, _), per_visit in zip(batch, rankings, strict=True):
                readouts = [{"layer": visit, "tokens": clean(tokenizer, ranks, special)}
                            for visit, ranks in zip(VISITS, per_visit, strict=True)]
                stream.write(json.dumps({"id": item_id, "readouts": readouts}, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"Read {min(start + QUESTIONS_PER_REQUEST, len(inputs))}/{len(inputs)} questions", flush=True)


if __name__ == "__main__":
    main()
