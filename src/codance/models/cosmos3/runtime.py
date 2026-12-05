"""Load Cosmos3 and generate Physics-IQ video continuations."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoTokenizer
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig, TransformerConfig
from vllm_omni.diffusion.forward_context import set_forward_context
from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import (
    get_cosmos3_post_process_func,
    get_cosmos3_pre_process_func,
)
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

from codance.config import REASONER_LORA_ALPHA, REASONER_LORA_RANK, checkpoint_policy_files
from codance.data.prompt_contract import EVENT_CONTRACT

from .common import load_negative_prompt
from .conditioning_lora import inject_cosmos_conditioning_lora, sync_cosmos_conditioning_lora
from .lora import (
    DEFAULT_REASONER_LORA_TARGETS,
    inject_cosmos_reasoner_lora,
    iter_lora_parameters,
    load_cosmos_reasoner_lora,
    read_reasoner_lora_metadata,
)
from .pipeline import CoDanceImageToVideoPipeline
from .reasoner import (
    CosmosInternalReasonerRuntime,
    CosmosReasonerAdapter,
    ReasonerSamplingConfig,
    load_cosmos_reasoner_processor,
)


class CosmosRuntime:
    def __init__(self, args: argparse.Namespace, *, rank: int, world_size: int):
        self.args, self.rank, self.world_size = args, rank, world_size
        self.model_path = args.cosmos_model.resolve()
        if args.framework_root is not None:
            sys.path.insert(0, str(args.framework_root))
        pipeline_path = f"{CoDanceImageToVideoPipeline.__module__}.{CoDanceImageToVideoPipeline.__name__}"
        transformer_config = TransformerConfig.from_dict(
            json.loads((self.model_path / "transformer" / "config.json").read_text(encoding="utf-8"))
        )
        parallel = DiffusionParallelConfig(data_parallel_size=self.world_size)
        custom_pipeline_args: dict[str, Any] = {
            "pipeline_class": pipeline_path,
            "codance_compile": bool(getattr(args, "cosmos_compile", False)),
        }
        custom_pipeline_args.update({"action_gen": False, "sound_gen": False})
        sft_checkpoint = getattr(args, "cosmos_sft_checkpoint", None)
        if sft_checkpoint is not None:
            # Overlay the video SFT export or merged inference weights.
            custom_pipeline_args["codance_checkpoint_path"] = str(sft_checkpoint)
        self.od_config = OmniDiffusionConfig.from_kwargs(
            model=str(self.model_path),
            model_class_name="Cosmos3OmniDiffusersPipeline",
            dtype=torch.bfloat16,
            tf_model_config=transformer_config,
            num_gpus=self.world_size,
            parallel_config=parallel,
            master_port=int(args.master_port),
            diffusion_load_format="custom_pipeline",
            custom_pipeline_args=custom_pipeline_args,
            enforce_eager=True,
            diffusion_attention_backend=str(getattr(args, "cosmos_attention_backend", "TORCH_SDPA")),
            model_config={"guardrails": False},
        )
        self.worker = DiffusionWorker(
            local_rank=int(args.local_rank),
            rank=self.rank,
            od_config=self.od_config,
            skip_load_model=True,
        )
        self.worker.load_model(
            load_format="custom_pipeline",
            custom_pipeline_name=pipeline_path,
        )
        self.worker.init_lora_manager()
        self.pipeline = self.worker.model_runner.pipeline
        self.module = self.pipeline.transformer
        self.reasoner_runtime: CosmosInternalReasonerRuntime | None = None
        self.reasoner: CosmosReasonerAdapter | None = None
        self.reasoner_sampling: ReasonerSamplingConfig | None = None
        if getattr(args, "load_reasoner", True):
            self._load_reasoner()
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path / "text_tokenizer",
            local_files_only=True,
        )
        self.negative_prompt, self.negative_prompt_metadata = load_negative_prompt(self.model_path)
        self.preprocess = get_cosmos3_pre_process_func(self.od_config)
        self.postprocess = get_cosmos3_post_process_func(self.od_config)

    def _load_reasoner(self) -> None:
        args = self.args
        reasoner_prompt_path = getattr(args, "cosmos_reasoner_system_prompt", None)
        if reasoner_prompt_path is None:
            raise ValueError("cosmos_internal_reasoner requires cosmos_reasoner_system_prompt")
        # vLLM's diffusion ``language_model`` only exposes UND K/V
        # conditioning.  Load the official Cosmos3 Qwen3-VL reasoner
        # pathway from the same checkpoint beside it; this is the internal
        # 8B VLM used by native Physics-IQ evaluation.
        self.reasoner_runtime = CosmosInternalReasonerRuntime(
            self.model_path, device="cuda", attention_backend=args.reasoner_attention_backend
        )
        reasoner_processor = load_cosmos_reasoner_processor(self.model_path)
        self.reasoner = CosmosReasonerAdapter(
            self.reasoner_runtime.model,
            reasoner_processor,
            system_prompt=Path(reasoner_prompt_path).read_text(encoding="utf-8"),
            prompt_contract=str(getattr(args, "prompt_contract", EVENT_CONTRACT)),
            device="cuda",
        )
        self.reasoner_sampling = ReasonerSamplingConfig(
            max_new_tokens=args.max_tokens,
            do_sample=args.reasoner_do_sample,
            temperature=args.reasoner_temperature,
            top_k=args.reasoner_top_k,
            top_p=args.reasoner_top_p,
            repetition_penalty=args.reasoner_repetition_penalty,
            presence_penalty=args.reasoner_presence_penalty,
        )
        self.lora_rank = int(getattr(args, "reasoner_lora_rank", REASONER_LORA_RANK))
        self.lora_alpha = float(getattr(args, "reasoner_lora_alpha", REASONER_LORA_ALPHA))
        adapter_path = getattr(args, "reasoner_lora_adapter", None)
        if adapter_path is not None:
            adapter_path = Path(adapter_path).expanduser().resolve()
            self.lora_rank, self.lora_alpha = read_reasoner_lora_metadata(adapter_path)
        inject_cosmos_reasoner_lora(
            self.reasoner_runtime.model,
            rank=self.lora_rank,
            alpha=self.lora_alpha,
            target_modules=DEFAULT_REASONER_LORA_TARGETS,
        )
        if adapter_path is not None:
            load_cosmos_reasoner_lora(self.reasoner_runtime.model, adapter_path)
        self.conditioning_wrappers: dict[str, Any] = {}
        language_model = self.module.language_model
        for parameter in language_model.parameters():
            parameter.requires_grad_(False)
        self.conditioning_wrappers = inject_cosmos_conditioning_lora(
            self.module,
            rank=self.lora_rank,
            alpha=self.lora_alpha,
        )["wrappers"]
        self.sync_conditioning_lora()

    def sync_conditioning_lora(self) -> None:
        """Copy the reasoner adapter into the conditioning wrappers."""
        pairs = iter_lora_parameters(self.reasoner_runtime.model)
        sync_cosmos_conditioning_lora(self.conditioning_wrappers, pairs)

    def _request(self, prompt: str, image_path: Path, seed: int) -> OmniDiffusionRequest:
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        sampling = OmniDiffusionSamplingParams(
            height=self.args.height,
            width=self.args.width,
            num_frames=self.args.num_frames,
            num_inference_steps=self.args.num_steps,
            guidance_scale=self.args.guidance_scale,
            seed=seed,
            num_outputs_per_prompt=1,
            frame_rate=self.args.fps,
            max_sequence_length=self.args.max_sequence_length,
            output_type="pt",
            extra_args={"flow_shift": self.args.flow_shift},
        )
        request = OmniDiffusionRequest(
            prompt={
                "prompt_token_ids": self.tokenizer(prompt, add_special_tokens=False).input_ids,
                "prompt": prompt,
                "negative_prompt": self.negative_prompt,
                "multi_modal_data": {"image": image},
            },
            sampling_params=sampling,
            request_id=f"codance_{image_path.stem}_{seed}_{self.rank}",
        )
        return self.preprocess(request)

    def load_joint_checkpoint(self, checkpoint: Path) -> None:
        """Restore both trained policies and publish the reasoner adapter to UND."""
        generator_path, reasoner_path = checkpoint_policy_files(checkpoint)
        state = torch.load(generator_path, map_location="cpu", mmap=True, weights_only=True)
        self.module.load_state_dict(state, strict=True)
        del state
        load_cosmos_reasoner_lora(self.reasoner_runtime.model, reasoner_path)
        self.sync_conditioning_lora()
        self.module.reset_cache()

    @torch.inference_mode()
    def generate_videos(self, prompts: list[str], images: list[Path], seeds: list[int]):
        """Batch rewritten prompts with their own first frames through standard UniPC I2V."""
        requests = [
            self._request(prompt, image, seed) for prompt, image, seed in zip(prompts, images, seeds, strict=True)
        ]
        self.module.eval()
        with set_forward_context(vllm_config=self.worker.vllm_config, omni_diffusion_config=self.od_config):
            outputs = self.pipeline.forward(DiffusionRequestBatch(requests=requests))
        videos = [
            self.postprocess(output.output, output_type="pt", sampling_params=request.sampling_params)[0]
            for output, request in zip(outputs, requests, strict=True)
        ]
        return videos
