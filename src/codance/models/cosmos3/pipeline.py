# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Cosmos3 image-to-video inference with batched switch frames and prompts."""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch
from diffusers.utils.torch_utils import randn_tensor
from safetensors import safe_open
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniDiffusersPipeline
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch


def load_policy_checkpoint(module: torch.nn.Module, path: str | Path) -> Path:
    """Load the full state dictionary from a legacy Cosmos checkpoint."""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"missing Cosmos policy snapshot: {path}")
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    module.load_state_dict(state, strict=True)
    del state
    return path


def cosmos_export_key_to_diffusers(name: str) -> str | None:
    """Invert the official Cosmos DCP-export naming into release naming.

    The official exporter writes weights under ``model.net``.
    vLLM-Omni reads the corresponding Diffusers transformer names.
    """
    prefix = "model.net."
    if not name.startswith(prefix):
        raise ValueError(f"unsupported Cosmos exported checkpoint key: {name}")
    key = name[len(prefix) :]
    top_level_prefixes = (
        ("vae2llm.", "proj_in."),
        ("llm2vae.", "proj_out."),
        ("sound2llm.", "audio_proj_in."),
        ("llm2sound.", "audio_proj_out."),
        ("action2llm.", "action_proj_in."),
        ("llm2action.", "action_proj_out."),
        ("time_embedder.mlp.0.", "time_embedder.linear_1."),
        ("time_embedder.mlp.2.", "time_embedder.linear_2."),
    )
    for source, target in top_level_prefixes:
        if key.startswith(source):
            return target + key[len(source) :]
    if key == "sound_modality_embed":
        return "audio_modality_embed"
    if key == "action_modality_embed":
        return "action_modality_embed"
    if key.startswith("action_pos_embed.") or key.startswith("latent_pos_embed."):
        return key
    if key.startswith("language_model.visual."):
        return None
    if key.startswith("language_model.lm_head."):
        return "lm_head." + key[len("language_model.lm_head.") :]
    language_prefix = "language_model.model."
    if not key.startswith(language_prefix):
        return None
    key = key[len(language_prefix) :]
    for source, target in (
        ("self_attn.q_proj_moe_gen.", "self_attn.add_q_proj."),
        ("self_attn.k_proj_moe_gen.", "self_attn.add_k_proj."),
        ("self_attn.v_proj_moe_gen.", "self_attn.add_v_proj."),
        ("self_attn.o_proj_moe_gen.", "self_attn.to_add_out."),
        ("self_attn.q_norm_moe_gen.", "self_attn.norm_added_q."),
        ("self_attn.k_norm_moe_gen.", "self_attn.norm_added_k."),
        ("self_attn.q_proj.", "self_attn.to_q."),
        ("self_attn.k_proj.", "self_attn.to_k."),
        ("self_attn.v_proj.", "self_attn.to_v."),
        ("self_attn.o_proj.", "self_attn.to_out."),
        ("self_attn.q_norm.", "self_attn.norm_q."),
        ("self_attn.k_norm.", "self_attn.norm_k."),
    ):
        if source in key:
            key = key.replace(source, target, 1)
            break
    return key


def iter_cosmos_export_weights(path: str | Path) -> Iterator[tuple[str, torch.Tensor]]:
    """Stream an official exported Cosmos checkpoint without a 30GB copy.

    Accepts either a consolidated safetensors file or the sharded export
    directory (``model.safetensors.index.json`` plus per-shard files).  Each
    shard is opened once and its tensors are converted to the Diffusers-style
    transformer namespace on the fly; tensors the overlay does not consume
    (the visual tower) are skipped.  Official LoRA exports retain the frozen
    base weight beside ``lora_A`` and ``lora_B``.  Merge those adapters into
    the corresponding inference weight while it is streamed so vLLM receives
    the trained model rather than the unchanged base tensor.
    """
    path = Path(path).resolve()
    if path.is_file() and path.suffix == ".safetensors":
        shards = [path]
        weight_map = None
        export_root = path.parent
    elif path.is_dir() and (path / "model.safetensors.index.json").is_file():
        index = json.loads((path / "model.safetensors.index.json").read_text(encoding="utf-8"))
        shards = [path / name for name in sorted(set(index["weight_map"].values()))]
        weight_map = {name: path / shard for name, shard in index["weight_map"].items()}
        export_root = path
    else:
        raise FileNotFoundError(
            f"official Cosmos export must be a safetensors file or a sharded export "
            f"directory with model.safetensors.index.json: {path}"
        )
    for shard in shards:
        if not shard.is_file():
            raise FileNotFoundError(f"official Cosmos export shard is missing: {shard}")

    with ExitStack() as stack:
        readers = {shard: stack.enter_context(safe_open(str(shard), framework="pt", device="cpu")) for shard in shards}
        if weight_map is None:
            weight_map = {name: path for name in readers[path].keys()}
        names = set(weight_map)
        suffix_a = ".lora_A.weight"
        suffix_b = ".lora_B.weight"
        lora_modules = {name[: -len(suffix_a)] for name in names if name.endswith(suffix_a)}
        if lora_modules:
            config = json.loads((export_root / "config.json").read_text(encoding="utf-8"))
            model_config = config["model"]["config"]
            rank = int(model_config["lora_rank"])
            scale = float(model_config["lora_alpha"]) / rank
            merge_device = torch.device("cuda")
            for module in lora_modules:
                if (
                    f"{module}.weight" not in names
                    or f"{module}{suffix_b}" not in names
                    or int(readers[weight_map[f"{module}{suffix_a}"]].get_tensor(f"{module}{suffix_a}").shape[0])
                    != rank
                ):
                    raise ValueError(f"incomplete official Cosmos LoRA module: {module}")

        for name in sorted(names):
            if name.endswith((suffix_a, suffix_b)):
                continue
            tensor = readers[weight_map[name]].get_tensor(name)
            if name.endswith(".weight") and name[: -len(".weight")] in lora_modules:
                module = name[: -len(".weight")]
                lora_a_name = f"{module}{suffix_a}"
                lora_b_name = f"{module}{suffix_b}"
                lora_a = readers[weight_map[lora_a_name]].get_tensor(lora_a_name)
                lora_b = readers[weight_map[lora_b_name]].get_tensor(lora_b_name)
                tensor = torch.addmm(
                    tensor.to(device=merge_device, dtype=torch.float32),
                    lora_b.to(device=merge_device, dtype=torch.float32),
                    lora_a.to(device=merge_device, dtype=torch.float32),
                    alpha=scale,
                ).to(device="cpu", dtype=tensor.dtype)
                del lora_a, lora_b
            mapped = cosmos_export_key_to_diffusers(name)
            if mapped is not None:
                yield mapped, tensor


# The official video-only SFT exporter deliberately omits the unchanged audio
# and action heads.  They remain base-model weights after the SFT overlay.  Be
# exact here: accepting any other missing key would hide a broken export or key
# conversion.
_BASE_ONLY_MULTIMODAL_WEIGHTS = frozenset(
    {
        "transformer.action_modality_embed",
        "transformer.action_proj_in.bias.weight",
        "transformer.action_proj_in.fc.weight",
        "transformer.action_proj_out.bias.weight",
        "transformer.action_proj_out.fc.weight",
        "transformer.audio_modality_embed",
        "transformer.audio_proj_in.bias",
        "transformer.audio_proj_in.weight",
        "transformer.audio_proj_out.bias",
        "transformer.audio_proj_out.weight",
    }
)


def _masked_cross_attention_local(
    module: torch.nn.Module,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_und: torch.Tensor,
    v_und: torch.Tensor,
) -> torch.Tensor:
    """Run batched GEN attention while excluding right-padded UND tokens."""
    text_mask = getattr(module, "_codance_und_attention_mask", None)
    if text_mask is None:
        return module._codance_original_forward_local(q, k, v, k_und, v_und)

    batch_size, generation_length = q.shape[:2]
    if text_mask.ndim != 2 or text_mask.shape != k_und.shape[:2]:
        raise ValueError(
            f"Cosmos3 variable-text mask/cache mismatch: mask={tuple(text_mask.shape)}, k_und={tuple(k_und.shape)}"
        )
    if text_mask.shape[0] != batch_size:
        raise ValueError(f"Cosmos3 variable-text batch mismatch: mask={text_mask.shape[0]}, query={batch_size}")

    k_all = torch.cat([k_und, k], dim=1)
    v_all = torch.cat([v_und, v], dim=1)
    generation_mask = torch.ones(
        (batch_size, generation_length),
        dtype=torch.bool,
        device=k_all.device,
    )
    attention_mask = torch.cat(
        [text_mask.to(device=k_all.device, dtype=torch.bool), generation_mask],
        dim=1,
    )
    # vLLM bundles an FA2 dispatcher that supports Ada (sm_89).  Import it
    # directly: this host also has an FA3 package, but FA3 is Hopper-only and
    # its generic backend wins auto-detection before dying with "no kernel
    # image" on L20D.  Packing here avoids both that bad dispatch and SDPA's
    # O(B*H*Q*K) dense-mask fallback.
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    key_lengths = attention_mask.sum(dim=1, dtype=torch.int32)
    key_indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    packed_key = k_all.reshape(-1, *k_all.shape[2:])[key_indices].contiguous()
    packed_value = v_all.reshape(-1, *v_all.shape[2:])[key_indices].contiguous()
    packed_query = q.flatten(0, 1).contiguous()
    cu_seqlens_q = torch.arange(
        0,
        (batch_size + 1) * generation_length,
        generation_length,
        dtype=torch.int32,
        device=q.device,
    )
    cu_seqlens_k = torch.nn.functional.pad(
        torch.cumsum(key_lengths, dim=0, dtype=torch.int32),
        (1, 0),
    )
    output = flash_attn_varlen_func(
        q=packed_query,
        k=packed_key,
        v=packed_value,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=generation_length,
        max_seqlen_k=int(key_lengths.max().item()),
        causal=False,
        softmax_scale=float(module.attn.softmax_scale),
    )
    if isinstance(output, tuple):
        output = output[0]
    output = output.reshape(batch_size, generation_length, *output.shape[1:])
    return output.reshape(batch_size, generation_length, -1)


def _variable_text_transformer_forward(module: torch.nn.Module, *args, **kwargs):
    """Extend upstream Cosmos3 batching without changing singleton semantics.

    Upstream right-pads token IDs correctly, but rejects unequal real lengths
    because GEN cross-attention did not receive the padding mask.  Real UND K/V
    are unaffected by right padding under causal attention.  We therefore build
    per-sample mRoPE/KV caches from the true mask, apply that mask in every GEN
    cross-attention layer, and pass an all-real proxy mask only through the
    upstream guard.  Equal-length and singleton calls retain the original path.
    """
    if args:
        raise TypeError("CoDance Cosmos3 transformer batching requires keyword arguments")
    text_mask = kwargs.get("text_mask")
    text_ids = kwargs.get("text_ids")
    hidden_states = kwargs.get("hidden_states")
    video_shape = kwargs.get("video_shape")
    if not all(isinstance(value, torch.Tensor) for value in (text_mask, text_ids, hidden_states)):
        raise TypeError("Cosmos3 variable-text batching requires tensor text_mask/text_ids/hidden_states")
    if not isinstance(video_shape, tuple) or len(video_shape) != 3:
        raise ValueError(f"invalid Cosmos3 video_shape: {video_shape!r}")
    if text_mask.shape != text_ids.shape or text_mask.ndim != 2:
        raise ValueError(
            f"Cosmos3 text IDs/mask must share [B,S], got {tuple(text_ids.shape)} and {tuple(text_mask.shape)}"
        )
    mask = text_mask.to(dtype=torch.bool)
    # A zero may only be followed by zeros: the cache reasoning relies on true
    # right padding and would be invalid for an interior attention hole.
    if not torch.equal(mask, mask.to(torch.int64).cumprod(dim=1).to(torch.bool)):
        raise ValueError("Cosmos3 variable-text batching requires contiguous right padding")
    text_lengths = mask.sum(dim=1)
    variable_lengths = bool(text_lengths.min().item() != text_lengths.max().item())

    cross_attention_modules = module._codance_cross_attention_modules
    for cross_attention in cross_attention_modules:
        cross_attention._codance_und_attention_mask = mask if variable_lengths else None

    if not variable_lengths:
        return module._codance_original_forward(**kwargs)

    if kwargs.get("action_latents") is not None or kwargs.get("sound_latents") is not None:
        raise ValueError("variable-text request batching is currently restricted to pure video I2V")
    controls = kwargs.get("control_latents")
    if controls is not None and (not isinstance(controls, (list, tuple)) or len(controls) > 0):
        raise ValueError("variable-text request batching does not support transfer-control latents")

    if module.cached_kv is None:
        t, height, width = (int(value) for value in video_shape)
        hp, wp, _, _ = module._pad_to_patch_size(height, width)
        freqs_und, freqs_gen = module._compute_rope_freqs(
            mask,
            t,
            hp,
            wp,
            kwargs.get("fps"),
            hidden_states.device,
            hidden_states.dtype,
            num_vision_items=1,
            share_vision_temporal_positions=False,
        )
        # Keep the full padded width.  The per-sample mask above prevents GEN
        # queries from observing padding; real K/V exactly match singleton runs.
        module.cached_kv = module.language_model(text_ids, freqs_und)
        module.cached_freqs_gen = freqs_gen
    else:
        cached_widths = {int(key.shape[1]) for key, _ in module.cached_kv}
        if cached_widths != {int(text_ids.shape[1])}:
            raise ValueError(
                "Cosmos3 reused a variable-text cache with the wrong width: "
                f"cache={sorted(cached_widths)}, text={text_ids.shape[1]}"
            )

    guarded_kwargs = dict(kwargs)
    guarded_kwargs["text_mask"] = torch.ones_like(text_mask)
    return module._codance_original_forward(**guarded_kwargs)


def enable_variable_text_batching(transformer: torch.nn.Module) -> None:
    """Install an instance-local, dependency-safe Cosmos3 padding-mask bridge."""
    if getattr(transformer, "_codance_variable_text_batching", False):
        return
    cross_attention_modules = [
        child for child in transformer.modules() if child.__class__.__name__ == "Cosmos3CrossAttention"
    ]
    if not cross_attention_modules:
        raise RuntimeError("Cosmos3 transformer exposes no cross-attention modules")
    for module in cross_attention_modules:
        module._codance_original_forward_local = module._forward_local
        module._codance_und_attention_mask = None
        module._forward_local = _masked_cross_attention_local.__get__(module, type(module))
    transformer._codance_cross_attention_modules = tuple(cross_attention_modules)
    transformer._codance_original_forward = transformer.forward
    transformer.forward = _variable_text_transformer_forward.__get__(transformer, type(transformer))
    transformer._codance_variable_text_batching = True


def _slice_batch_tree(value: Any, index: int) -> Any:
    """Keep one leading-batch item while preserving the batch dimension."""
    if isinstance(value, torch.Tensor):
        return value[index : index + 1]
    if isinstance(value, dict):
        return {key: _slice_batch_tree(item, index) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_slice_batch_tree(item, index) for item in value)
    return value


class CoDanceImageToVideoPipeline(Cosmos3OmniDiffusersPipeline):
    """Run the native UniPC sampler with one prompt, image and seed per video."""

    supports_request_batch = True

    @staticmethod
    def _right_pad_prompt_tensors(
        ids: list[torch.Tensor],
        masks: list[torch.Tensor],
        pad_token_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not ids or len(ids) != len(masks):
            raise ValueError("Cosmos3 prompt batch is empty or misaligned")
        max_length = max(int(tensor.shape[1]) for tensor in ids)
        padded_ids: list[torch.Tensor] = []
        padded_masks: list[torch.Tensor] = []
        for token_ids, attention_mask in zip(ids, masks, strict=True):
            if token_ids.ndim != 2 or token_ids.shape[0] != 1 or attention_mask.shape != token_ids.shape:
                raise ValueError("Cosmos3 tokenized prompts must each have shape [1, S]")
            padding = max_length - int(token_ids.shape[1])
            if padding:
                token_ids = torch.cat(
                    [
                        token_ids,
                        torch.full(
                            (1, padding),
                            pad_token_id,
                            dtype=token_ids.dtype,
                            device=token_ids.device,
                        ),
                    ],
                    dim=1,
                )
                attention_mask = torch.cat(
                    [
                        attention_mask,
                        torch.zeros(
                            (1, padding),
                            dtype=attention_mask.dtype,
                            device=attention_mask.device,
                        ),
                    ],
                    dim=1,
                )
            padded_ids.append(token_ids)
            padded_masks.append(attention_mask)
        return torch.cat(padded_ids, dim=0), torch.cat(padded_masks, dim=0)

    def _format_and_tokenize_prompts(self, prompt, negative_prompt, *args, **kwargs):
        prompt_batch = getattr(self, "_codance_prompt_batch", None)
        if prompt_batch is not None:
            negative_batch = self._codance_negative_prompt_batch
            if len(prompt_batch) != len(negative_batch) or len(prompt_batch) != self._codance_batch_size:
                raise ValueError("Cosmos3 native prompt batch does not match its image/noise batch")
            tokenized = [
                super(CoDanceImageToVideoPipeline, self)._format_and_tokenize_prompts(
                    item_prompt,
                    item_negative,
                    *args,
                    **kwargs,
                )
                for item_prompt, item_negative in zip(prompt_batch, negative_batch, strict=True)
            ]
            cond_ids, cond_masks, uncond_ids, uncond_masks = zip(*tokenized, strict=True)
            pad_token_id = self.tokenizer.pad_token_id
            if pad_token_id is None:
                pad_token_id = self.tokenizer.eos_token_id
            if pad_token_id is None:
                raise ValueError("Cosmos3 tokenizer has neither pad_token_id nor eos_token_id")
            batched_cond = self._right_pad_prompt_tensors(list(cond_ids), list(cond_masks), int(pad_token_id))
            batched_uncond = self._right_pad_prompt_tensors(
                list(uncond_ids),
                list(uncond_masks),
                int(pad_token_id),
            )
            return (*batched_cond, *batched_uncond)

        tensors = super()._format_and_tokenize_prompts(prompt, negative_prompt, *args, **kwargs)
        batch_size = int(getattr(self, "_codance_batch_size", 1))
        return tuple(tensor.expand(batch_size, -1).contiguous() for tensor in tensors)

    def load_weights(self, weights):
        # CoDance publishes the time embedding in FP32. Allocate its destination before the loader copies the tensors.
        self.transformer.time_embedder.float()
        loaded = super().load_weights(weights)
        enable_variable_text_batching(self.transformer)
        custom_args = dict(getattr(self.od_config, "custom_pipeline_args", None) or {})
        if custom_args.get("codance_compile"):
            original = self.transformer._codance_original_forward
            self.transformer._codance_original_forward = torch.compile(original, dynamic=True)
        checkpoint = custom_args.get("codance_checkpoint_path")
        self._codance_checkpoint_path = None
        if checkpoint is not None:
            checkpoint_path = Path(checkpoint).resolve()
            is_export_overlay = (checkpoint_path.is_file() and checkpoint_path.suffix == ".safetensors") or (
                checkpoint_path.is_dir() and (checkpoint_path / "model.safetensors.index.json").is_file()
            )
            if is_export_overlay:
                # The official pure-video SFT snapshot omits unchanged optional
                # audio/action heads.  Temporarily disable only the upstream
                # per-call completeness check while streaming the overlay; the
                # modules and their already-loaded base weights remain intact.
                sound_gen = bool(getattr(self.transformer, "sound_gen", False))
                action_gen = bool(getattr(self.transformer, "action_gen", False))
                self.transformer.sound_gen = False
                self.transformer.action_gen = False
                try:
                    overlay_loaded = super().load_weights(iter_cosmos_export_weights(checkpoint_path))
                finally:
                    self.transformer.sound_gen = sound_gen
                    self.transformer.action_gen = action_gen
                missing = sorted(set(loaded) - set(overlay_loaded))
                unexpected = sorted(set(overlay_loaded) - set(loaded))
                expected_missing = sorted(set(loaded) & _BASE_ONLY_MULTIMODAL_WEIGHTS)
                if missing != expected_missing or unexpected:
                    raise ValueError(
                        "official Cosmos video-SFT overlay coverage is invalid: "
                        f"missing={missing[:20]}, expected_base_only={expected_missing}, "
                        f"unexpected={unexpected[:20]}, "
                        f"base_count={len(loaded)}, overlay_count={len(overlay_loaded)}"
                    )
            else:
                checkpoint_path = load_policy_checkpoint(self.transformer, checkpoint_path)
            self._codance_checkpoint_path = str(checkpoint_path)
        return loaded

    def _decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode independent videos in batches of at most eight."""
        chunk = 8
        if latents.shape[0] <= chunk:
            return super()._decode_latents(latents)
        return torch.cat(
            [super()._decode_latents(latents[start : start + chunk]) for start in range(0, latents.shape[0], chunk)],
            dim=0,
        )

    def _prepare_latents_i2v(self, image_tensor, height, width, num_frames, generator):
        if self._codance_batch_size == 1:
            return super()._prepare_latents_i2v(image_tensor, height, width, num_frames, self._codance_generators[0])
        frames = (num_frames - 1) // self.vae_scale_factor_temporal + 1
        spatial = self.vae_scale_factor_spatial
        latents = randn_tensor(
            (
                self._codance_batch_size,
                self.transformer.latent_channel_size,
                frames,
                height // spatial,
                width // spatial,
            ),
            generator=self._codance_generators,
            device=self.device,
            dtype=self.dtype,
        )
        image_latent = self._encode_conditioning_image_latent(image_tensor)
        latents[:, :, :1] = image_latent
        mask = torch.ones(self._codance_batch_size, 1, frames, 1, 1, device=self.device, dtype=self.dtype)
        mask[:, :, 0] = 0
        return latents, mask, image_latent

    def forward(self, req: DiffusionRequestBatch) -> list[DiffusionOutput]:
        self._codance_batch_size = req.num_reqs
        self._codance_generators = [
            torch.Generator(device=self.device).manual_seed(sp.seed) for sp in req.sampling_params_list
        ]
        self._codance_prompt_batch = None
        self._codance_negative_prompt_batch = None
        try:
            if req.num_reqs == 1:
                return [super().forward(req)]

            prompts = req.prompts
            self._codance_prompt_batch = [prompt["prompt"] for prompt in prompts]
            self._codance_negative_prompt_batch = [prompt["negative_prompt"] for prompt in prompts]
            images = [prompt["additional_information"]["preprocessed_image"] for prompt in prompts]
            first = copy.copy(req.requests[0])
            first.prompt = dict(prompts[0])
            first.prompt["additional_information"] = {
                **prompts[0]["additional_information"],
                "preprocessed_image": torch.cat([image.reshape(1, *image.shape[-3:]) for image in images]),
            }
            output = super().forward(DiffusionRequestBatch(requests=[first]))
            outputs = []
            for index in range(req.num_reqs):
                sample = copy.copy(output)
                sample.output = _slice_batch_tree(output.output, index)
                outputs.append(sample)
            return outputs
        finally:
            self._codance_batch_size = 1
            self._codance_generators = []
            self._codance_prompt_batch = None
            self._codance_negative_prompt_batch = None
