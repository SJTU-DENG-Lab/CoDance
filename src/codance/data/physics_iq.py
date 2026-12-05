"""Physics-IQ Verified I2V inputs and official output names."""

import csv
import re
from pathlib import Path

from codance.config import FIXED_I2V_PREFIX

_SCENARIO = re.compile(
    r"(?P<id>\d{4})_perspective-(?P<view>left|center|right)_take-(?P<take>[12])_trimmed-(?P<scene>.+)\.mp4"
)


def load_physics_iq(descriptions: Path, root: Path) -> list[dict]:
    with descriptions.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    samples = []
    for row in rows:
        scenario = _SCENARIO.fullmatch(row["scenario"]).groupdict()
        if scenario["take"] == "1":
            image = (
                f"{scenario['id']}_switch-frames_anyFPS_perspective-{scenario['view']}_trimmed-{scenario['scene']}.jpg"
            )
            samples.append(
                {
                    "sample_id": scenario["id"],
                    "scene": scenario["scene"],
                    "perspective": scenario["view"],
                    "category": row["category"],
                    "source_prompt": row["description"].removeprefix(FIXED_I2V_PREFIX + " "),
                    "benchmark_prompt": row["description"],
                    "image_path": root / "switch-frames" / image,
                    "video_name": row["generated_video_name"],
                }
            )
    return sorted(samples, key=lambda sample: sample["sample_id"])
