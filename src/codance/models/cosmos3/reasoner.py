"""Load and run the native multimodal Cosmos3 reasoner."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from codance.data.prompt_contract import CONTRACTS, EVENT_CONTRACT


@dataclass(frozen=True)
class ReasonerSamplingConfig:
    """Autoregressive sampling settings for the event rewrite."""

    max_new_tokens: int = 1024
    do_sample: bool = True
    temperature: float = 1.0
    top_k: int = 50
    top_p: float = 0.95
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0


def _processor_inputs(processor: Any, image: Any, messages: list[dict[str, Any]]) -> dict[str, Any]:
    if not callable(getattr(processor, "apply_chat_template", None)):
        raise TypeError("Cosmos3 reasoner processor must expose apply_chat_template")
    values = processor.apply_chat_template(
        [
            *messages[:-1],
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": messages[-1]["content"]},
                ],
            },
        ],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    if not isinstance(values, Mapping) or "input_ids" not in values:
        raise RuntimeError("Cosmos3 reasoner processor did not return input_ids")
    return dict(values)


def _move_inputs(values: Mapping[str, Any], device: Any) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in values.items():
        if hasattr(value, "to"):
            moved[key] = value.to(device=device)
        else:
            moved[key] = value
    input_ids = moved["input_ids"]
    if input_ids.ndim == 1:
        moved["input_ids"] = input_ids.unsqueeze(0)
    if "attention_mask" in moved and moved["attention_mask"].ndim == 1:
        moved["attention_mask"] = moved["attention_mask"].unsqueeze(0)
    return moved


def _map_cosmos_reasoner_source_name(source_name: str) -> str | None:
    """Map Cosmos release/export names into the native Qwen reasoner tree."""
    if source_name.startswith("model.net.language_model."):
        source_name = source_name[len("model.net.language_model.") :]
    elif source_name.startswith("model.language_model."):
        source_name = source_name[len("model.language_model.") :]
    elif source_name.startswith("model.visual."):
        source_name = f"visual.{source_name[len('model.visual.') :]}"

    if source_name.startswith("visual."):
        return source_name
    if source_name.startswith(("blocks.", "patch_embed.", "pos_embed.", "merger.", "deepstack_merger_list.")):
        return f"visual.{source_name}"
    if source_name in {"lm_head.weight", "embed_tokens.weight", "norm.weight", "norm_moe_gen.weight"}:
        if source_name == "lm_head.weight":
            return source_name
        return f"model.{source_name}"
    if source_name.startswith("layers."):
        parts = source_name.split(".")
        layer = parts[1]
        rest = ".".join(parts[2:])
        rest = {
            "self_attn.to_q.weight": "self_attn.q_proj.weight",
            "self_attn.to_k.weight": "self_attn.k_proj.weight",
            "self_attn.to_v.weight": "self_attn.v_proj.weight",
            "self_attn.to_out.weight": "self_attn.o_proj.weight",
            "self_attn.norm_q.weight": "self_attn.q_norm.weight",
            "self_attn.norm_k.weight": "self_attn.k_norm.weight",
            "self_attn.add_q_proj.weight": "self_attn.q_proj_moe_gen.weight",
            "self_attn.add_k_proj.weight": "self_attn.k_proj_moe_gen.weight",
            "self_attn.add_v_proj.weight": "self_attn.v_proj_moe_gen.weight",
            "self_attn.to_add_out.weight": "self_attn.o_proj_moe_gen.weight",
            "self_attn.norm_added_q.weight": "self_attn.q_norm_moe_gen.weight",
            "self_attn.norm_added_k.weight": "self_attn.k_norm_moe_gen.weight",
        }.get(rest, rest)
        return f"model.layers.{layer}.{rest}"
    return source_name if source_name.startswith("model.") else f"model.{source_name}"


class CosmosInternalReasonerRuntime:
    """Load the multimodal Qwen reasoner for switch-frame caption generation.

    The root safetensors index maps text and vision tensors to their shards.
    Cosmos3 exports with a separate vision encoder load it from
    ``vision_encoder/model.safetensors``.
    """

    def __init__(
        self,
        checkpoint: Path,
        *,
        device: Any = "cuda",
        dtype: Any | None = None,
        vision_checkpoint: Path | None = None,
        attention_backend: str = "TORCH_SDPA",
    ) -> None:
        import torch
        from cosmos_framework.model.generator.mot.unified_mot import (
            Qwen3VLMoTConfig,
        )
        from safetensors import safe_open

        from .decoding import create_resident_reasoner

        self.checkpoint = Path(checkpoint).expanduser().resolve()
        self.vision_checkpoint = (
            Path(vision_checkpoint).expanduser().resolve() if vision_checkpoint is not None else self.checkpoint
        )
        self.device = torch.device(device)
        self.dtype = dtype or torch.bfloat16
        if not self.checkpoint.is_dir():
            raise FileNotFoundError(f"Cosmos3 reasoner checkpoint is not a directory: {self.checkpoint}")
        if not (self.checkpoint / "model.safetensors.index.json").is_file():
            raise FileNotFoundError(
                "Cosmos3 internal reasoner needs the native model.safetensors index: "
                f"{self.checkpoint / 'model.safetensors.index.json'}"
            )

        # The model config bundled with Cosmos3 points at the exact Qwen3-VL
        # architecture used by OmniMoT.  We keep this lookup in the framework
        # checkout rather than relying on a network/HuggingFace download.
        config_path = (
            Path(
                __import__(
                    "cosmos_framework.model.generator.reasoner.qwen3_vl.configuration_qwen3_vl",
                    fromlist=["__file__"],
                ).__file__
            )
            .resolve()
            .parent
            / "configs"
            / "Qwen3-VL-8B-Instruct.json"
        )
        if not config_path.is_file():
            raise FileNotFoundError(f"Cosmos Qwen3-VL config is missing: {config_path}")
        config_dict = json.loads(config_path.read_text(encoding="utf-8"))
        # Cosmos' VFM config constructs the dense reasoner with qk_norm on the
        # understanding pathway.  Build the visual tower through the same
        # ``include_visual=True`` gate used by native Cosmos inference.  The
        # public Nano snapshot stores its ViT in ``vision_encoder/`` while an
        # exported EMA snapshot folds the same tensors into the root index;
        # constructing it here keeps both layouts on the exact native class.
        config = Qwen3VLMoTConfig(
            config_dict,
            qk_norm_for_text=True,
            qk_norm_for_diffusion=True,
            include_visual=True,
        )
        with torch.device("meta"):
            self.model = create_resident_reasoner(config)
        self.model.to_empty(device=self.device)
        self.model.to(dtype=self.dtype)
        # ``to_empty`` also clears the non-persistent RoPE buffers.  They are
        # intentionally absent from safetensor checkpoints, but the native
        # Cosmos constructor reinitializes them in ``net.init_weights`` before
        # loading weights.  Reproduce that step here (for both text mRoPE and
        # the ViT rotary embedding) or image-conditioned logits silently use
        # an all-zero frequency table and diverge from native eval.
        self.model.init_weights(buffer_device=self.device)
        # The official mRoPE implementation requires its inverse-frequency
        # buffer to remain FP32 even when the reasoner weights are BF16.
        rotary = getattr(getattr(self.model, "model", None), "rotary_emb", None)
        if rotary is not None and hasattr(rotary, "inv_freq"):
            rotary.inv_freq = rotary.inv_freq.float()

        # Stream local release shards using the native Qwen3 tensor-name mapping.
        index = json.loads((self.checkpoint / "model.safetensors.index.json").read_text(encoding="utf-8"))
        target = self.model.state_dict()
        loaded = set()
        shard_handles: dict[str, Any] = {}

        try:
            for source_name, shard_name in index["weight_map"].items():
                destination_name = _map_cosmos_reasoner_source_name(source_name)
                if destination_name is None:
                    continue
                destination = target.get(destination_name)
                if destination is None:
                    # Diffusion-only heads are expected in the superset root
                    # checkpoint and are not part of the reasoner model.
                    continue
                handle = shard_handles.get(shard_name)
                if handle is None:
                    handle = safe_open(str(self.checkpoint / shard_name), framework="pt", device="cpu")
                    shard_handles[shard_name] = handle
                value = handle.get_tensor(source_name).to(device=self.device, dtype=destination.dtype)
                if tuple(value.shape) != tuple(destination.shape):
                    raise ValueError(
                        f"Cosmos reasoner tensor shape mismatch for {source_name}: "
                        f"checkpoint={tuple(value.shape)} model={tuple(destination.shape)}"
                    )
                with torch.no_grad():
                    destination.copy_(value)
                loaded.add(destination_name)
        finally:
            for handle in shard_handles.values():
                handle.__exit__(None, None, None)
        missing = {
            name for name in target if not name.startswith("visual.") and name not in loaded and "_moe_gen" not in name
        }
        if missing:
            raise ValueError(f"Cosmos reasoner checkpoint is missing tensors: {sorted(missing)[:12]}")

        vision_path = self.vision_checkpoint / "vision_encoder" / "model.safetensors"
        visual_target = self.model.visual.state_dict()
        visual_loaded = {name.removeprefix("visual.") for name in loaded if name.startswith("visual.")}
        # Native public snapshots keep the ViT in a separate vision_encoder
        # file.  Exported EMA snapshots already loaded it above, so only use
        # the fallback when that root index did not contain the complete tower.
        if visual_loaded != set(visual_target):
            if not vision_path.is_file():
                missing_visual = sorted(set(visual_target) - visual_loaded)
                raise FileNotFoundError(
                    "Cosmos3 internal reasoner requires a complete visual tower; "
                    f"missing {missing_visual[:8]} and no {vision_path}"
                )
            with safe_open(str(vision_path), framework="pt", device="cpu") as handle:
                for name in handle.keys():
                    destination = visual_target.get(name)
                    if destination is None:
                        raise ValueError(f"unexpected Cosmos vision tensor {name!r}")
                    value = handle.get_tensor(name).to(device=self.device, dtype=destination.dtype)
                    if tuple(value.shape) != tuple(destination.shape):
                        raise ValueError(
                            f"Cosmos vision tensor shape mismatch for {name}: "
                            f"checkpoint={tuple(value.shape)} model={tuple(destination.shape)}"
                        )
                    with torch.no_grad():
                        destination.copy_(value)
                    visual_loaded.add(name)
            missing_visual = set(visual_target) - visual_loaded
            if missing_visual:
                raise ValueError(f"Cosmos vision checkpoint is missing tensors: {sorted(missing_visual)[:8]}")
        from .attention import configure_reasoner_attention

        configure_reasoner_attention(self.model, attention_backend)
        self.model.eval()
        self.parameter_count = sum(parameter.numel() for parameter in self.model.parameters())

    @property
    def language_model(self) -> Any:
        return self.model


def load_cosmos_reasoner_processor(checkpoint: Path):
    from cosmos_framework.data.generator.processors.qwen3vl_processor import Qwen3VLProcessor

    return Qwen3VLProcessor(str(checkpoint))


class CosmosReasonerAdapter:
    """Generate the event rewrite for checkpoints with a separate reasoner adapter."""

    def __init__(self, network, processor, *, system_prompt, prompt_contract=EVENT_CONTRACT, device="cuda"):
        self.model = network
        self.processor = processor
        self.system_prompt = system_prompt.rstrip("\n")
        self.contract = CONTRACTS[prompt_contract]
        self.device = device

    def rewrite(self, *, image, source_prompt, seed, config, duration_seconds):
        messages = self.contract.messages(source_prompt, self.system_prompt, duration_seconds)
        inputs = _move_inputs(_processor_inputs(self.processor, image, messages), self.device)
        tokenizer = self.processor.tokenizer
        tokens = self.model.generate_reasoner_text(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            pixel_values=inputs["pixel_values"],
            image_grid_thw=inputs["image_grid_thw"],
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            seed=seed,
            return_only_new_tokens=True,
            **asdict(config),
        )
        raw = tokenizer.decode(tokens[0].tolist(), skip_special_tokens=True).strip()
        return {"raw_completion": raw, "rewritten_prompt": self.contract.parse(raw)}
