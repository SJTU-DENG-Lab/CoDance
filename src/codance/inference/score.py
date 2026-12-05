"""Score generated continuations with the official Physics-IQ Verified evaluator."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import yaml


def score_run(run_dir: Path, workers: int = 0) -> Path:
    run_dir = run_dir.resolve()
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    dataset = Path(config["benchmark"]["root"])
    run = config["run"]
    names = [f"{run['name']}-bpp-run_{index:02d}" for index in range(1, len(run["seeds"]) + 1)]
    scores = run_dir / "scores"
    scores.mkdir(exist_ok=True)
    output = Path(mkdtemp(prefix="evaluation-", dir=scores))
    benchmark_name = "physics-IQ-benchmark-verified"
    print(f"Scoring into {output}", flush=True)
    with TemporaryDirectory(prefix="work-", dir=output) as scratch:
        work = Path(scratch)
        # The evaluator writes FPS conversions and generated masks inside its benchmark tree.
        for subdir in ("split-videos/testing", "video-masks/real"):
            target = work / benchmark_name / subdir
            target.mkdir(parents=True)
            for fps_dir in (dataset / subdir).glob("*FPS"):
                (target / fps_dir.name).symlink_to(fps_dir.resolve(), target_is_directory=True)

        inputs = []
        for name in names:
            videos = work / "inputs" / name
            videos.mkdir(parents=True)
            # The evaluator renames its inputs. Give it links to the MP4s only.
            for video in (run_dir / name).glob("*.mp4"):
                (videos / video.name).symlink_to(video)
            inputs.append(str(videos))

        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "physiq.run_physics_iq",
                "--input_folders",
                *inputs,
                "--output_folder",
                str(output),
                "--descriptions_file",
                config["benchmark"]["descriptions"],
                "--benchmark_base_folder",
                str(work),
                "--n_process",
                str(workers),
            ],
            check=True,
        )

    for seed, name in zip(run["seeds"], names, strict=True):
        metrics = output / benchmark_name / "results" / f"{name}_metrics.json"
        score = json.loads(metrics.read_text())["final_score_view"] * 100
        print(f"Physics-IQ Verified (seed {seed}) = {score:.2f}    {metrics}", flush=True)
    return output
