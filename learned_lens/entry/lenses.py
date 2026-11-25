"""A token lens, written as functions that run inside an NDIF trace.

A lens here takes ``h``, the state entering one layer visit at the read position (a tensor of
shape [hidden]), and returns scores over the vocabulary ([vocabulary]). Everything in these
functions executes on NDIF; only the top ten token ids per visit are sent back.
"""


import torch


def layers(model):
    """The decoder layers: 24 of them, of which 6 to 17 run three times per forward pass."""
    return model.model.language_model.layers


def visit_address(config, visit: int) -> tuple[int, int]:
    """Where a layer visit happens: which layer, and which of that layer's runs (0, 1 or 2).

    One token passes through 48 visits, numbered 0 to 47 in the order they run: layers 0-5 once,
    then layers 6-17 three times over, then layers 18-23 once. ``config`` is the model's text
    configuration, which holds those numbers.
    """
    start, end, passes = config.loop_layer_index_start, config.loop_layer_index_end, config.loop_num_passes
    looped = end - start
    if not 0 <= visit < config.num_hidden_layers + looped * (passes - 1):
        raise ValueError(f"there is no layer visit {visit}")
    if visit < start:
        return visit, 0
    if visit < start + looped * passes:
        return start + (visit - start) % looped, (visit - start) // looped
    return visit - looped * (passes - 1), 0


def logit_lens(model, h):
    """The model's own final norm and unembedding, applied early. No trained weights.

    The model also soft-caps its logits, which does not change their order, so it is left out.
    """
    return model.lm_head(model.model.language_model.norm(h))


def decode_coda(model, layer, position):
    """Exit the core at layer 17 and run Inkling's native coda on that visit's state."""
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
    from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance

    blocks = layer.inputs[0][1]
    hidden = layer.output
    config = model.config.text_config
    positions = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
    mask_args = dict(config=config, inputs_embeds=hidden, attention_mask=None,
                     cache=None, position_ids=positions)
    masks = {"full_attention": create_causal_mask(**mask_args),
             "sliding_attention": create_sliding_window_causal_mask(**mask_args)}
    distances = {kind: get_relative_distance(hidden, None, is_sliding=(kind == "sliding_attention"))
                 for kind in masks}
    llm = model.model.language_model
    for i in range(config.loop_layer_index_end, config.num_hidden_layers):
        decoder = llm.layers[i]
        kind = decoder.attention_type
        out = decoder(hidden, blocks, attention_mask=masks[kind], relative_distance=distances[kind],
                      cache=None, conv_mask=None, position_ids=positions)
        if i % config.n_layers_per_attn_res_block == 0:
            blocks = torch.cat([blocks.to(hidden.device), hidden.unsqueeze(-2)], dim=-2)
        hidden = out
    state = llm.final_input(blocks[:, position:position+1], hidden[:, position:position+1])[0]
    return model.lm_head(llm.norm(state).to(hidden.dtype))[0, 0]


def visit_scores(model, layer_index, position, block_width, method):
    """Read one visit at one position with the frozen model's vocabulary head."""
    layer = layers(model)[layer_index]
    if method in {"coda", "coda_control"}:
        if method == "coda" and layer_index == 17:
            return decode_coda(model, layer, position)
        return logit_lens(model, layer.output[0, position])
    if method in {"message", "message_control"}:
        # At a coda anchor both variants use the same post-layer state.
        if method == "message_control" or layer_index >= 18:
            return logit_lens(model, layer.output[0, position])
        # Inkling delivers Q/K/V/MLP messages as the third input to this visit.
        # Read the MLP message at the chosen position before the gate applies it.
        args = layer.inputs[0]
        message = args[2][0, position, 3]
        return logit_lens(model, message.to(args[0].dtype))
    if method == "starter":
        return logit_lens(model, layer.input[0, position])

    if method == "active":
        return logit_lens(model, layer.output[0, position])

    # On entry to a block boundary the previous block is still the active block.
    # The layer archives it before returning its new partial sum.
    if method == "moe":
        hidden = layer.input[0, position]
        state = layer.post_attention_layernorm.input[0, position]
        return logit_lens(model, state.to(hidden.dtype))

    hidden, blocks = layer.inputs[0][:2]
    active = hidden[:, position : position + 1]
    completed = blocks[:, position : position + 1]
    if layer_index % block_width == 0:
        completed = torch.cat([completed, active.unsqueeze(-2)], dim=-2)
    current = layer.output[:, position : position + 1]
    llm = model.model.language_model
    mixed = llm.final_input(completed, current)[0]
    # Inkling normalizes the mix in float32, then casts back before unembedding.
    return model.lm_head(llm.norm(mixed).to(active.dtype))[0, 0]


def fetch(repository: str, filename: str, token: str | None = None) -> dict:
    """A lens's published weights, downloaded by NDIF itself: a dict of tensors.

    The starter lens has no weights and does not call this. A lens that does publishes them to
    the Hugging Face Hub as a safetensors file and calls this at the top of the session, before
    any trace, so that they are fetched once per request and never travel in it. The file is read
    straight into memory and nothing is left on NDIF's disk. NDIF has no Hugging Face token of
    its own, so a private repository needs yours passed as ``token``.
    """
    import urllib.request

    import safetensors.torch

    request = urllib.request.Request(f"https://huggingface.co/{repository}/resolve/main/{filename}")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=600) as response:
        return safetensors.torch.load(response.read())


def trained_scores(model, position, run, weights):
    layer = layers(model)[17]
    h = layer.output[0, position]
    x = model.model.language_model.norm(h).float()
    z = x @ weights["down"][run].to(x.device)
    if weights["nonlinear"].item():
        z = torch.nn.functional.gelu(z)
    adapted = x + z @ weights["up"][run].to(x.device)
    return model.lm_head(adapted.to(h.dtype))
