"""Autoregressive scheduling for complete, rank-local Cosmos reasoner replicas."""

import torch


@torch.no_grad()
def generate_replica_text(
    causal_lm,
    input_ids,
    max_new_tokens,
    *,
    pixel_values=None,
    image_grid_thw=None,
    pixel_values_videos=None,
    video_grid_thw=None,
    attention_mask=None,
    eos_token_id=None,
    pad_token_id=None,
    do_sample=False,
    temperature=1.0,
    top_k=None,
    top_p=None,
    repetition_penalty=1.0,
    presence_penalty=0.0,
    seed=None,
    return_only_new_tokens=False,
):
    from cosmos_framework.model.generator.mot.unified_mot import ReasonerKVCache, _sample_next_token
    from cosmos_framework.model.generator.reasoner.qwen3_vl.utils import prepare_multimodal_reasoner_inputs

    model, batch, device = causal_lm.model, input_ids.shape[0], input_ids.device
    cache = ReasonerKVCache.empty(len(model.layers))
    position_base = None
    if pixel_values is not None or pixel_values_videos is not None:
        embeddings, visual_mask, visual_stack, positions, deltas = prepare_multimodal_reasoner_inputs(
            causal_lm,
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
        )
        hidden = model.reasoner_forward(
            None,
            cache=cache,
            position_ids=positions,
            inputs_embeds=embeddings,
            visual_pos_masks=visual_mask,
            deepstack_visual_embeds=visual_stack,
        )
        position_base = deltas.long().unsqueeze(0).expand(3, -1, -1)
    else:
        hidden = model.reasoner_forward(input_ids, cache=cache)
    logits = causal_lm.lm_head(hidden[:, -1])
    seen = output_seen = None
    if repetition_penalty != 1.0:
        seen = torch.zeros(batch, logits.shape[-1], device=device, dtype=torch.bool)
        seen.scatter_(1, input_ids, True)
    if presence_penalty != 0.0:
        output_seen = torch.zeros(batch, logits.shape[-1], device=device, dtype=torch.bool)
    generator = torch.Generator(device=device).manual_seed(seed) if seed is not None else None
    eos_ids = [eos_token_id] if isinstance(eos_token_id, int) else (eos_token_id or [])
    eos = torch.tensor(eos_ids, device=device, dtype=input_ids.dtype)
    pad_id = pad_token_id if pad_token_id is not None else (eos_ids[0] if eos_ids else 0)
    padding = torch.full((batch,), pad_id, device=device, dtype=input_ids.dtype)
    finished = torch.zeros(batch, device=device, dtype=torch.bool)
    output = input_ids.new_empty(batch, max_new_tokens)
    count = 0
    for position in range(max_new_tokens):
        token = _sample_next_token(
            logits,
            do_sample=do_sample,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            seen_mask=seen,
            output_seen_mask=output_seen,
            generator=generator,
        )
        token = torch.where(finished, padding, token)
        output[:, position] = token
        count = position + 1
        if seen is not None:
            seen.scatter_(1, token.unsqueeze(1), True)
        if output_seen is not None:
            output_seen.scatter_(1, token.unsqueeze(1), True)
        finished |= (token.unsqueeze(1) == eos).any(dim=1)
        if eos_ids and finished.all().item():
            break
        if count < max_new_tokens:
            positions = position_base + cache.seq_len if position_base is not None else None
            hidden = model.reasoner_forward(token.unsqueeze(1), cache=cache, position_ids=positions)
            logits = causal_lm.lm_head(hidden[:, -1])
    result = output[:, :count]
    return result if return_only_new_tokens else torch.cat((input_ids, result), dim=1)


def create_resident_reasoner(config):
    from cosmos_framework.model.generator.mot.unified_mot import Qwen3VLTextForCausalLM

    class ResidentCosmosReasoner(Qwen3VLTextForCausalLM):
        def generate_reasoner_text(self, input_ids, max_new_tokens, **kwargs):
            return generate_replica_text(self, input_ids, max_new_tokens, **kwargs)

    return ResidentCosmosReasoner(config)
