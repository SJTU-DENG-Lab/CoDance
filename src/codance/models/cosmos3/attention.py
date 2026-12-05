"""Scaled dot-product attention for the native Cosmos reasoner."""

from types import MethodType

import torch
import torch.nn.functional as F


def reasoner_attention(self, hidden_states, cos, sin, cache=None, layer_idx=0):
    batch, length, _ = hidden_states.shape
    q = self.q_norm(self.q_proj(hidden_states).view(batch, length, self.num_attention_heads, self.head_dim))
    k = self.k_norm(self.k_proj(hidden_states).view(batch, length, self.num_key_value_heads, self.head_dim))
    v = self.v_proj(hidden_states).view(batch, length, self.num_key_value_heads, self.head_dim)
    q, k = self._apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=2)
    if cache is not None:
        k, v = cache.update(layer_idx, k, v)
    output = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        is_causal=length > 1 and k.shape[1] == length,
        scale=self.scaling,
        enable_gqa=self.num_attention_heads != self.num_key_value_heads,
    )
    return self.o_proj(output.transpose(1, 2).reshape(batch, length, -1))


def configure_reasoner_attention(model: torch.nn.Module, backend: str) -> None:
    if backend == "TORCH_SDPA":
        for layer in model.model.layers:
            layer.self_attn.reasoner_forward = MethodType(reasoner_attention, layer.self_attn)
        for block in model.visual.blocks:
            block.attn.config._attn_implementation = "sdpa"
    elif backend != "native":
        raise ValueError(f"unknown reasoner attention backend: {backend}")
