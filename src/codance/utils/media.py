"""Video output in the Cosmos tensor layout [T,C,H,W], range [0,1]."""

from fractions import Fraction
from pathlib import Path

import av
import torch


def write_mp4(video: torch.Tensor, path: Path, *, fps, frame_count: int) -> dict:
    rate = Fraction(str(fps))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.mp4")
    frames = video[:frame_count].clamp(0, 1).mul(255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    with av.open(str(temporary), mode="w") as container:
        stream = container.add_stream("libx264", rate=rate)
        stream.width, stream.height = frames.shape[2], frames.shape[1]
        stream.pix_fmt = "yuv420p"
        for array in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(array, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    temporary.replace(path)
    return {
        "path": str(path),
        "frame_count": len(frames),
        "fps": float(rate),
        "duration_seconds": len(frames) / float(rate),
        "width": frames.shape[2],
        "height": frames.shape[1],
    }
