"""Apply legacy Cosmos3 reasoner adapters during inference."""

from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open

DEFAULT_REASONER_LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class CosmosReasonerLoraLinear(torch.nn.Linear):
    """A linear layer with a low-rank residual.

    Subclassing ``nn.Linear`` preserves the attributes expected by Cosmos'
    fused/packed Qwen code while retaining the original ``weight`` parameter
    name.  LoRA parameters are stored in FP32 and cast for the matrix multiplications.
    """

    def __init__(self, base: torch.nn.Linear, rank: int, alpha: float) -> None:
        super().__init__(
            base.in_features,
            base.out_features,
            bias=base.bias is not None,
            device="meta",
            dtype=base.weight.dtype,
        )
        self.weight = base.weight
        if base.bias is not None:
            self.bias = base.bias
        self.lora_A = torch.nn.Parameter(
            torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32)
        )
        self.lora_B = torch.nn.Parameter(
            torch.empty(base.out_features, rank, device=base.weight.device, dtype=torch.float32)
        )
        self.lora_rank = int(rank)
        self.lora_alpha = float(alpha)
        torch.nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        torch.nn.init.zeros_(self.lora_B)

    @property
    def lora_scaling(self) -> float:
        return self.lora_alpha / self.lora_rank

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        base_output = F.linear(input, self.weight, self.bias)
        a = self.lora_A.to(device=input.device, dtype=input.dtype)
        b = self.lora_B.to(device=input.device, dtype=input.dtype)
        residual = F.linear(F.linear(input, a), b)
        return base_output + residual * self.lora_scaling


def _iter_target_children(
    network: torch.nn.Module,
    target_modules: set[str],
) -> Iterable[tuple[str, torch.nn.Module, str, torch.nn.Module]]:
    """Yield only text-understanding Linear children, never visual/gen paths."""
    for parent_name, parent in list(network.named_modules()):
        for child_name, child in list(parent.named_children()):
            full_name = f"{parent_name}.{child_name}" if parent_name else child_name
            if child_name not in target_modules or not isinstance(child, torch.nn.Linear):
                continue
            if not full_name.startswith("model.layers."):
                continue
            if "_moe_gen" in full_name:
                continue
            yield full_name, parent, child_name, child


def inject_cosmos_reasoner_lora(
    network: torch.nn.Module,
    *,
    rank: int = 16,
    alpha: float = 32.0,
    target_modules: Iterable[str] = DEFAULT_REASONER_LORA_TARGETS,
) -> None:
    """Freeze ``network`` and attach LoRA to the Qwen und pathway."""
    if rank <= 0 or alpha <= 0:
        raise ValueError(f"rank and alpha must be positive, got rank={rank}, alpha={alpha}")
    target_set = {str(value).strip() for value in target_modules if str(value).strip()}
    if not target_set:
        raise ValueError("target_modules cannot be empty")
    if any("_moe_gen" in name for name in target_set):
        raise ValueError("generation-pathway modules are not allowed in reasoner LoRA targets")

    replaced: list[str] = []
    for full_name, parent, child_name, child in _iter_target_children(network, target_set):
        setattr(parent, child_name, CosmosReasonerLoraLinear(child, rank, alpha))
        replaced.append(full_name)
    if not replaced:
        raise RuntimeError(f"no Qwen understanding Linear matched targets {sorted(target_set)}")

    network.requires_grad_(False)


def iter_lora_parameters(network: torch.nn.Module) -> list[tuple[str, torch.nn.Parameter]]:
    """Return adapter parameters in stable name order."""
    values = [
        (name, parameter)
        for name, parameter in network.named_parameters()
        if name.endswith(".lora_A") or name.endswith(".lora_B")
    ]
    values.sort(key=lambda item: item[0])
    if not values:
        raise RuntimeError("network has no Cosmos reasoner LoRA parameters")
    return values


def _adapter_metadata(path: Path) -> tuple[int, float]:
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
    try:
        rank = int(metadata["rank"])
        alpha = float(metadata["alpha"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"LoRA adapter {path} lacks numeric rank/alpha metadata") from exc
    return rank, alpha


def read_reasoner_lora_metadata(path: Path) -> tuple[int, float]:
    """Return the (rank, alpha) recorded in a saved reasoner adapter."""
    return _adapter_metadata(path)


def load_cosmos_reasoner_lora(network: torch.nn.Module, adapter: Path) -> dict[str, Any]:
    """Copy a saved adapter into an already-injected network's LoRA tensors."""
    path = Path(adapter).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"missing Cosmos reasoner LoRA adapter: {path}")
    rank, alpha = _adapter_metadata(path)
    parameters = dict(network.named_parameters())
    injected = {name for name in parameters if name.endswith((".lora_A", ".lora_B"))}
    loaded = 0
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        for name in handle.keys():
            if not name.endswith((".lora_A", ".lora_B")):
                raise ValueError(f"unexpected non-LoRA tensor in {path}: {name}")
            parameter = parameters.get(name)
            if parameter is None:
                raise KeyError(f"adapter tensor is absent from injected network: {name}")
            value = handle.get_tensor(name)
            if tuple(value.shape) != tuple(parameter.shape):
                raise ValueError(
                    f"LoRA shape mismatch for {name}: adapter={tuple(value.shape)} model={tuple(parameter.shape)}"
                )
            with torch.no_grad():
                parameter.copy_(value.to(device=parameter.device, dtype=parameter.dtype))
            loaded += 1
            injected.discard(name)
    if not loaded:
        raise ValueError(f"LoRA adapter contains no tensors: {path}")
    if injected:
        raise ValueError(f"injected network has LoRA tensors absent from adapter: {sorted(injected)[:12]}")
    return {"path": str(path), "rank": int(rank), "alpha": float(alpha), "tensors": loaded}
