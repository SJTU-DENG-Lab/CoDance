"""Apply a saved reasoner adapter to the video model's conditioning path.

The conditioning transformer uses Diffusers projection names. These wrappers
map the reasoner adapter onto its matching conditioning projections.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

ATTN_NAME_MAP = {
    "q_proj": "to_q",
    "k_proj": "to_k",
    "v_proj": "to_v",
    "o_proj": "to_out",
}
MLP_NAMES = ("gate_proj", "up_proj", "down_proj")
CONDITIONING_CHILD_NAMES = (*ATTN_NAME_MAP.values(), *MLP_NAMES)


def reasoner_name_to_conditioning_path(name: str) -> str:
    """Map a reasoner LoRA tensor name to its conditioning wrapper key.

    ``model.layers.N.self_attn.q_proj.lora_A`` becomes
    ``layers.N.self_attn.to_q``; mlp names keep their projection suffix.
    """
    body = name.rsplit(".", 1)[0]
    if not body.startswith("model."):
        raise ValueError(f"reasoner LoRA tensor name lacks the model. prefix: {name}")
    body = body[len("model.") :]
    if ".self_attn." in body:
        prefix, projection = body.rsplit(".", 1)
        if projection not in ATTN_NAME_MAP:
            raise ValueError(f"reasoner attention projection is not a LoRA target: {name}")
        body = f"{prefix}.{ATTN_NAME_MAP[projection]}"
    return body


class CosmosConditioningLoraLinear(torch.nn.Module):
    """A frozen conditioning projection with its saved FP32 LoRA residual."""

    def __init__(self, base: torch.nn.Module, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        weight = base.weight
        out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
        self.lora_A = torch.nn.Parameter(torch.empty(rank, in_features, device=weight.device, dtype=torch.float32))
        self.lora_B = torch.nn.Parameter(torch.empty(out_features, rank, device=weight.device, dtype=torch.float32))
        self.lora_rank = int(rank)
        self.lora_alpha = float(alpha)
        torch.nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        torch.nn.init.zeros_(self.lora_B)
        self.lora_A.requires_grad_(False)
        self.lora_B.requires_grad_(False)

    @property
    def lora_scaling(self) -> float:
        return self.lora_alpha / self.lora_rank

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        base_output = self.base(input)
        a = self.lora_A.to(input.dtype)
        b = self.lora_B.to(input.dtype)
        residual = F.linear(F.linear(input, a), b)
        return base_output + residual * self.lora_scaling


def inject_cosmos_conditioning_lora(
    transformer: torch.nn.Module,
    *,
    rank: int,
    alpha: float,
) -> dict[str, Any]:
    """Wrap the understanding-pathway linears of a pipeline transformer.

    Returns wrapper keys relative to ``transformer.language_model`` (for
    example ``layers.3.self_attn.to_q``) so the reasoner adapter can be
    copied in by translated name.
    """
    language_model = getattr(transformer, "language_model", None)
    if language_model is None:
        raise ValueError("Cosmos3 pipeline transformer exposes no language_model")
    wrappers: dict[str, Any] = {}
    for parent_name, parent in list(language_model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if child_name not in CONDITIONING_CHILD_NAMES:
                continue
            if isinstance(child, CosmosConditioningLoraLinear):
                continue
            if not hasattr(child, "weight"):
                continue
            key = f"{parent_name}.{child_name}" if parent_name else child_name
            wrapper = CosmosConditioningLoraLinear(child, rank, alpha)
            setattr(parent, child_name, wrapper)
            wrappers[key] = wrapper
    if not wrappers:
        raise ValueError("no conditioning linear matched LoRA targets")
    return {"modules": sorted(wrappers), "module_count": len(wrappers), "wrappers": wrappers}


def sync_cosmos_conditioning_lora(
    wrappers: dict[str, Any],
    reasoner_lora_pairs: list[tuple[str, torch.nn.Parameter]],
) -> int:
    """Copy reasoner adapter tensors into the conditioning wrappers by name."""
    copied = 0
    for name, parameter in reasoner_lora_pairs:
        key = reasoner_name_to_conditioning_path(name)
        wrapper = wrappers.get(key)
        if wrapper is None:
            raise KeyError(f"conditioning wrapper is missing for reasoner tensor {name}")
        target = wrapper.lora_A if name.endswith(".lora_A") else wrapper.lora_B
        with torch.no_grad():
            target.copy_(parameter.detach())
        copied += 1
    if copied != 2 * len(wrappers):
        raise ValueError(f"conditioning adapter sync is incomplete: copied={copied} wrappers={2 * len(wrappers)}")
    return copied


__all__ = [
    "CosmosConditioningLoraLinear",
    "inject_cosmos_conditioning_lora",
    "reasoner_name_to_conditioning_path",
    "sync_cosmos_conditioning_lora",
]
