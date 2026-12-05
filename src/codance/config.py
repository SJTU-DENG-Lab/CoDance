"""Resolve packaged profiles and user-supplied paths for CoDance inference."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import yaml

CONFIG_ROOT = Path(__file__).resolve().parent / "configs"
DEFAULT_INFERENCE_CONFIG = CONFIG_ROOT / "physics_iq_verified_codance_phy.yaml"
REASONER_LORA_RANK = 16
REASONER_LORA_ALPHA = 32
FIXED_I2V_PREFIX = (
    "Static locked-off single-shot with fixed frame throughout filmed with constant framerate in real-time. "
    "The scene shows a realistic scientific demonstration. "
    "The scene only contains the described setup and actions."
)


def project_path(value: str | Path | None) -> Path | None:
    if value is None:
        return None
    if isinstance(value, str) and value.startswith("package://"):
        return CONFIG_ROOT / value.removeprefix("package://")
    return Path(value).expanduser().resolve()


def read_policy_snapshot(checkpoint: Path) -> tuple[Path, dict]:
    if checkpoint.suffix == ".json":
        checkpoint = checkpoint.parent / json.loads(checkpoint.read_text())["checkpoint"]
    snapshot = json.loads((checkpoint / "snapshot.json").read_text())
    return checkpoint, snapshot


def checkpoint_policy_files(checkpoint: Path) -> tuple[Path, Path]:
    checkpoint, snapshot = read_policy_snapshot(checkpoint)
    return checkpoint / snapshot["generator_model"], checkpoint / snapshot["reasoner_adapter"]


def load_inference_config(
    path: Path,
    *,
    run_name: str | None = None,
    checkpoint: Path | None = None,
    resume: bool = False,
    reference_prompts: bool = False,
):
    values = copy.deepcopy(yaml.safe_load(project_path(path).read_text()))
    if run_name is not None:
        values["run"]["name"] = run_name
    if resume:
        run_root = project_path(values["run"]["output_root"]) / values["run"]["name"]
        return yaml.safe_load((run_root / "config.yaml").read_text())
    if checkpoint is not None:
        values["model"]["checkpoint"] = checkpoint
    selected = project_path(values["model"]["checkpoint"])
    if selected is not None and (selected / "model.safetensors.index.json").is_file():
        values["model"]["cosmos"] = selected
        values["model"]["checkpoint"] = None
    if reference_prompts:
        values["benchmark"]["conditioning"] = "package://references/codance_phy_seed0.jsonl"
    for section, keys in {
        "model": ("cosmos", "generator_checkpoint", "reasoner_adapter", "reasoner_prompt", "checkpoint"),
        "benchmark": ("root", "descriptions"),
        "run": ("output_root",),
        "runtime": ("framework_root",),
    }.items():
        for key in keys:
            value = project_path(values[section][key])
            values[section][key] = str(value) if value is not None else None
    for section, key in (("benchmark", "conditioning"), ("model", "video_encoder")):
        if values[section].get(key):
            values[section][key] = str(project_path(values[section][key]))
    return values
