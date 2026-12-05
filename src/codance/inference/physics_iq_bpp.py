"""Generate a source-locked rewrite and a native Cosmos V4.2 I2V prompt."""

import json
import math
import re

import torch
from cosmos_framework.model.generator.upsampler.prompts import build_messages, clean_response
from PIL import Image
from transformers import GenerationConfig

from codance.config import FIXED_I2V_PREFIX
from codance.data.prompt_contract import PromptContract
from codance.models.cosmos3.reasoner import (
    CosmosInternalReasonerRuntime,
    _map_cosmos_reasoner_source_name,
    _move_inputs,
    _processor_inputs,
    load_cosmos_reasoner_processor,
)

# Match strings as units so commas in caption text stay intact.
_BPP_JSON_TOKENS = re.compile(r'"(?:[^"\\]|\\.)*"|,(?=\s*[}\]])')
_EVENT_CONTRACT = PromptContract(max_words=80)


def parse_bpp(raw: str, duration_seconds: int) -> str:
    """Read the fenced BPP object, accepting the upsampler's trailing commas."""
    cleaned, _ = clean_response(raw)
    body = cleaned.removeprefix("```json").removesuffix("```").strip()
    body = _BPP_JSON_TOKENS.sub(lambda token: "" if token[0] == "," else token[0], body)
    caption = json.loads(body)
    if not isinstance(caption, dict):
        raise ValueError("Cosmos V4.2 BPP must be a JSON object.")
    caption.pop("scene_imagination", None)
    minutes, seconds = divmod(duration_seconds, 60)
    caption["duration"] = f"{minutes}:{seconds:02d}"
    return json.dumps(caption)


class PhysicsIQRewriter:
    """Run the two autoregressive stages with the merged checkpoint."""

    def __init__(self, args):
        runtime = CosmosInternalReasonerRuntime(args.cosmos_model, attention_backend=args.reasoner_attention_backend)
        self.model, self.device = runtime.model, runtime.device
        if args.cosmos_sft_checkpoint is not None:
            state = torch.load(args.cosmos_sft_checkpoint, map_location="cpu", mmap=True, weights_only=True)
            parameters = self.model.state_dict()
            with torch.no_grad():
                for key, value in state.items():
                    if key.startswith("language_model."):
                        name = _map_cosmos_reasoner_source_name(key.removeprefix("language_model."))
                        parameters[name].copy_(value)

        self.processor = load_cosmos_reasoner_processor(args.cosmos_model)
        self.generation_config = GenerationConfig.from_pretrained(args.cosmos_model, local_files_only=True)
        self.system_prompt = args.cosmos_reasoner_system_prompt.read_text(encoding="utf-8").rstrip("\n")
        self.duration_seconds = round((args.num_frames - 1) / args.fps)
        divisor = math.gcd(args.width, args.height)
        self.profile = {
            "aspect_ratio": f"{args.width // divisor},{args.height // divisor}",
            "resolution_w": args.width,
            "resolution_h": args.height,
            "fps": args.fps,
            "duration_secs": self.duration_seconds,
        }

    def _decode(self, inputs, *, max_tokens, token_config, attempt=0):
        tokens = self.model.generate_reasoner_text(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            pixel_values=inputs["pixel_values"],
            image_grid_thw=inputs["image_grid_thw"],
            eos_token_id=token_config.eos_token_id,
            pad_token_id=token_config.pad_token_id,
            max_new_tokens=max_tokens,
            do_sample=attempt > 0,
            temperature=0.7 if attempt else 1.0,
            top_k=20,
            top_p=0.8,
            presence_penalty=1.5,
            seed=attempt,
            return_only_new_tokens=True,
        )
        return self.processor.tokenizer.decode(tokens[0].tolist(), skip_special_tokens=True).strip()

    @torch.no_grad()
    def __call__(self, sample: dict) -> dict:
        with Image.open(sample["image_path"]) as source:
            image = source.convert("RGB")
        rewrite_messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": (
                    f"Source prompt (authoritative):\n{sample['benchmark_prompt']}\n\n"
                    "AUTHORITATIVE SOURCE EVENT BODY (use its object words and attributes exactly; "
                    "do not relabel objects from the image):\n"
                    f"{sample['source_prompt'].strip()}\n\n"
                    "OUTPUT BOUNDARY: return only future action/state sentences; omit all static setup "
                    "and begin with an unfinished action."
                ),
            },
        ]
        inputs = _move_inputs(_processor_inputs(self.processor, image, rewrite_messages), self.device)
        raw_rewrite = self._decode(inputs, max_tokens=256, token_config=self.processor.tokenizer)
        event = _EVENT_CONTRACT.parse(raw_rewrite)
        rewritten_prompt = f"{FIXED_I2V_PREFIX} {event}"

        bpp_messages = build_messages("i2v", rewritten_prompt, version="v4.2", **self.profile)
        inputs = _move_inputs(_processor_inputs(self.processor, image, bpp_messages), self.device)
        for attempt in range(5):
            raw_bpp = self._decode(inputs, max_tokens=20_000, token_config=self.generation_config, attempt=attempt)
            try:
                prompt = parse_bpp(raw_bpp, self.duration_seconds)
            except ValueError:
                continue
            return {
                "rewritten_event": event,
                "rewritten_prompt": rewritten_prompt,
                "bpp_prompt": prompt,
                "bpp_attempt": attempt,
            }
        raise ValueError(f"Cosmos V4.2 emitted invalid BPP JSON for sample {sample['sample_id']}")
