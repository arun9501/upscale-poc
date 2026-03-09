from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch

from ..logger import get_logger
from ..models import VideoMetadata

log = get_logger(__name__)


def load_video_frames(path: Path, metadata: VideoMetadata) -> Tuple[torch.Tensor, int]:
    """
    Load all video frames into a float32 tensor in [0, 1].

    Returns (frames_tensor, frame_count).
    Tensor shape: (N, H, W, C) with RGB channel order.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # OpenCV gives BGR uint8
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)

    cap.release()

    if not frames:
        raise RuntimeError(f"No frames decoded from video: {path}")

    arr = np.stack(frames, axis=0).astype("float32") / 255.0
    tensor = torch.from_numpy(arr)  # (N, H, W, C)

    decoded_count = tensor.shape[0]
    if metadata.frame_count is not None and metadata.frame_count != decoded_count:
        log.debug(
            "ffprobe reported %d frames, decoder returned %d frames",
            metadata.frame_count,
            decoded_count,
        )

    return tensor, decoded_count


def write_video_from_frames(
    frames: torch.Tensor,
    output_path: Path,
    fps: float,
) -> None:
    """
    Write frames (N, H, W, C) in [0,1] RGB to an H.264 MP4 without audio.
    """
    frames_np = (frames.clamp(0.0, 1.0).cpu().numpy() * 255.0).astype("uint8")
    n, h, w, c = frames_np.shape
    assert c == 3, "Expected 3-channel RGB frames"

    # OpenCV expects BGR
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {output_path}")

    for i in range(n):
        bgr = cv2.cvtColor(frames_np[i], cv2.COLOR_RGB2BGR)
        writer.write(bgr)

    writer.release()

