"""Generate Physics-IQ Verified continuations with CoDance checkpoints."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from datetime import timedelta
from pathlib import Path

import yaml

from codance.config import read_policy_snapshot
from codance.data.physics_iq import load_physics_iq


def model_args(config, *, local_rank, master_port):
    model, generation, runtime = (config[key] for key in ("model", "generation", "runtime"))
    args = argparse.Namespace(
        cosmos_model=Path(model["cosmos"]),
        cosmos_reasoner_system_prompt=Path(model["reasoner_prompt"]),
        height=generation["height"],
        width=generation["width"],
        fps=generation["fps"],
        num_frames=generation["frames"],
        num_steps=generation["steps"],
        guidance_scale=generation["guidance_scale"],
        flow_shift=generation["flow_shift"],
        max_sequence_length=generation["max_text_tokens"],
        cosmos_attention_backend=runtime["attention_backend"],
        cosmos_compile=runtime["compile"],
        reasoner_attention_backend=runtime["reasoner_attention_backend"],
        framework_root=Path(runtime["framework_root"]) if runtime["framework_root"] else None,
        local_rank=local_rank,
        master_port=master_port,
        load_reasoner=True,
        joint_checkpoint=None,
    )
    generator_checkpoint, reasoner_adapter = model["generator_checkpoint"], model["reasoner_adapter"]
    if model["checkpoint"]:
        checkpoint, snapshot = read_policy_snapshot(Path(model["checkpoint"]))
        if snapshot.get("policy_scope") == "cosmos_qwen_merged":
            args.cosmos_sft_checkpoint = checkpoint / snapshot["cosmos_model"]
            args.load_reasoner = False
            return args
        generator_checkpoint = None
        reasoner_adapter = checkpoint / snapshot["reasoner_adapter"]
        args.joint_checkpoint = checkpoint

    reasoner = config.get("reasoner")
    if reasoner is None:
        args.cosmos_sft_checkpoint = None
        args.load_reasoner = False
        return args
    return argparse.Namespace(
        **vars(args),
        cosmos_sft_checkpoint=Path(generator_checkpoint) if generator_checkpoint else None,
        reasoner_lora_adapter=Path(reasoner_adapter) if reasoner_adapter else None,
        reasoner_lora_rank=model["lora_rank"],
        reasoner_lora_alpha=model["lora_alpha"],
        prompt_contract="future_event_v1",
        reasoner_do_sample=reasoner["do_sample"],
        reasoner_temperature=reasoner["temperature"],
        reasoner_top_p=reasoner["top_p"],
        reasoner_top_k=reasoner["top_k"],
        reasoner_repetition_penalty=reasoner["repetition_penalty"],
        reasoner_presence_penalty=reasoner["presence_penalty"],
        max_tokens=reasoner["max_completion_tokens"],
    )


def _write_record(path: Path, record: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _prepare_prompts(args, samples, *, output_dir, resume):
    if args.framework_root is not None:
        sys.path.insert(0, str(args.framework_root))
    from codance.inference.physics_iq_bpp import PhysicsIQRewriter

    output_dir.mkdir(parents=True, exist_ok=True)
    rewriter = None
    for sample in samples:
        path = output_dir / f"{sample['sample_id']}.json"
        if resume and path.is_file():
            rewrite = json.loads(path.read_text(encoding="utf-8"))
        else:
            if rewriter is None:
                rewriter = PhysicsIQRewriter(args)
            rewrite = rewriter(sample)
            _write_record(path, rewrite)
            print(f"prepared BPP for {sample['sample_id']}", flush=True)
        sample["rewrite"] = rewrite


def infer_cases(
    model,
    samples,
    *,
    output_dir,
    seed,
    generation,
    batch_size,
    resume,
    conditioning="trained_reasoner_und_per_layer_kv",
):
    """Generate one continuation from each input's final prompt."""
    from PIL import Image

    from codance.utils.media import write_mp4

    output_dir.mkdir(parents=True, exist_ok=True)
    records_dir = output_dir / "records"
    records_dir.mkdir(exist_ok=True)
    pending = [
        sample
        for sample in samples
        if not (
            resume
            and (records_dir / f"{sample['sample_id']}.json").is_file()
            and (output_dir / sample["video_name"]).is_file()
        )
    ]
    duration = (generation["frames"] - 1) / generation["fps"]
    for offset in range(0, len(pending), batch_size):
        group = pending[offset : offset + batch_size]
        rewrites = []
        for sample in group:
            if "rewrite" in sample:
                rewrites.append(sample["rewrite"])
                continue
            with Image.open(sample["image_path"]) as image:
                rewrite = model.reasoner.rewrite(
                    image=image.convert("RGB"),
                    source_prompt=sample["source_prompt"],
                    seed=seed,
                    config=model.reasoner_sampling,
                    duration_seconds=duration,
                )
            rewrites.append(rewrite)
        videos = model.generate_videos(
            [rewrite.get("bpp_prompt", rewrite["rewritten_prompt"]) for rewrite in rewrites],
            [sample["image_path"] for sample in group],
            [seed] * len(group),
        )
        for sample, rewrite, video in zip(group, rewrites, videos, strict=True):
            encoded = write_mp4(
                video[1 : generation["frames"]],
                output_dir / sample["video_name"],
                fps=generation["fps"],
                frame_count=generation["frames"] - 1,
            )
            record = {
                "sample_id": sample["sample_id"],
                "source_prompt": sample["source_prompt"],
                "benchmark_prompt": sample["benchmark_prompt"],
                "image_path": str(sample["image_path"]),
                **rewrite,
                "seed": seed,
                "video": encoded,
                "conditioning": conditioning,
                "sampler": "UniPC",
            }
            _write_record(records_dir / f"{sample['sample_id']}.json", record)
            print(f"saved {encoded['path']}", flush=True)


def run(options):
    import torch
    import torch.distributed as dist

    config = options.config
    run_root = Path(config["run"]["output_root"]) / config["run"]["name"]
    samples = load_physics_iq(Path(config["benchmark"]["descriptions"]), Path(config["benchmark"]["root"]))
    if options.sample_ids:
        selected = {sample_id.strip() for sample_id in options.sample_ids.split(",")}
        unknown = selected.difference(sample["sample_id"] for sample in samples)
        if unknown:
            raise ValueError(f"Unknown Physics-IQ Verified sample IDs: {', '.join(sorted(unknown))}")
        samples = [sample for sample in samples if sample["sample_id"] in selected]
    rank, world_size, local_rank = (int(os.environ[key]) for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank), timeout=timedelta(hours=2))
    try:
        samples = samples[rank::world_size]
        if rank == 0 and not options.resume:
            run_root.mkdir(parents=True, exist_ok=True)
            with (run_root / "config.yaml").open("x", encoding="utf-8") as handle:
                yaml.safe_dump(config, handle, sort_keys=False)
        dist.barrier()
        args = model_args(config, local_rank=local_rank, master_port=int(os.environ["MASTER_PORT"]))
        conditioning_file = config["benchmark"].get("conditioning")
        if conditioning_file:
            with Path(conditioning_file).open(encoding="utf-8") as stream:
                captions = {row["name"]: row for row in map(json.loads, stream)}
            for sample in samples:
                row = captions[f"physics_iq_verified_{sample['sample_id']}"]
                sample["rewrite"] = {
                    "rewritten_event": row["rewritten_event"],
                    "rewritten_prompt": row["bpp_input"],
                    "bpp_prompt": row["prompt"],
                }
            if not args.joint_checkpoint and not getattr(args, "reasoner_lora_adapter", None):
                args.load_reasoner = False
        elif not args.load_reasoner:
            _prepare_prompts(args, samples, output_dir=run_root / "prompts", resume=options.resume)
            gc.collect()
            torch.cuda.empty_cache()
        from codance.models.cosmos3.runtime import CosmosRuntime

        model = CosmosRuntime(args, rank=rank, world_size=world_size)
        if args.joint_checkpoint:
            model.load_joint_checkpoint(args.joint_checkpoint)
        model.module.requires_grad_(False)
        if model.reasoner_runtime is not None:
            model.reasoner_runtime.model.requires_grad_(False)
        video_encoder = config["model"].get("video_encoder")
        if video_encoder:
            from safetensors import safe_open

            with torch.no_grad(), safe_open(video_encoder, framework="pt") as weights:
                for name in weights.keys():
                    model.module.language_model.get_parameter(name).copy_(weights.get_tensor(name))
                print(f"Loaded {len(weights.keys())} video encoder tensors from {video_encoder}", flush=True)
        for index, seed in enumerate(config["run"]["seeds"], 1):
            infer_cases(
                model,
                samples,
                output_dir=run_root / f"{config['run']['name']}-bpp-run_{index:02d}",
                seed=seed,
                generation=config["generation"],
                batch_size=config["runtime"]["batch_size"],
                resume=options.resume,
                conditioning="base_und_per_layer_kv" if video_encoder else "trained_reasoner_und_per_layer_kv",
            )
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    from codance.cli import main

    sys.exit(main(["infer", *sys.argv[1:]]))
