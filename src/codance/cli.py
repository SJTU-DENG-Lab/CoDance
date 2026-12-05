"""Run CoDance inference and official Physics-IQ Verified scoring."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

from codance.config import DEFAULT_INFERENCE_CONFIG, load_inference_config


def launch(module, argv, *, devices, log_path, workers="gpu"):
    env = os.environ.copy()
    if devices is not None:
        env.setdefault("CUDA_VISIBLE_DEVICES", ",".join(map(str, devices)))
    env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    env.setdefault("OMP_NUM_THREADS", "4")
    if "PYTORCH_ALLOC_CONF" not in env:
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    torchrun = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={workers}",
        "-m",
        module,
        *argv,
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", buffering=1) as log:
        with subprocess.Popen(torchrun, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as child:
            for line in child.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log.write(line)
            return child.wait()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    infer = modes.add_parser("infer", help="Generate benchmark videos with CoDance")
    infer.add_argument("--config", type=Path, default=DEFAULT_INFERENCE_CONFIG)
    infer.add_argument("--checkpoint", type=Path, help="Prepared model directory or a legacy policy checkpoint")
    infer.add_argument("--sample-ids", help="Comma-separated official view IDs")
    infer.add_argument(
        "--reference-prompts", action="store_true", help="Replay the 198 archived CoDance-phy seed-0 model prompts"
    )
    infer.add_argument("--run-name")
    infer.add_argument("--resume", action="store_true")
    infer.add_argument("--print-config", action="store_true")
    score = modes.add_parser("score", help="Score a complete Physics-IQ Verified run")
    score.add_argument("run_dir", type=Path, help="Inference directory containing config.yaml")
    score.add_argument("--workers", type=int, default=0, help="Parallel official metric workers (0 runs sequentially)")
    options = parser.parse_args(argv)
    if options.mode == "score":
        from codance.inference.score import score_run

        score_run(options.run_dir, options.workers)
        return
    config = load_inference_config(
        options.config,
        run_name=options.run_name,
        checkpoint=options.checkpoint,
        resume=options.resume,
        reference_prompts=options.reference_prompts,
    )
    if options.print_config:
        print(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), end="")
        return
    if "LOCAL_RANK" not in os.environ:
        run_dir = Path(config["run"]["output_root"]) / config["run"]["name"]
        return launch("codance.cli", argv, devices=config["runtime"]["gpus"], log_path=run_dir / "infer.log")

    from codance.inference.physics_iq_verified import run

    options.config = config
    run(options)


if __name__ == "__main__":
    sys.exit(main())
