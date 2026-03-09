from __future__ import annotations

import torch


def normalize_frames(frames: torch.Tensor) -> torch.Tensor:
    """
    Ensure frames are float32 in [0,1].

    Expects input of shape (N, H, W, C).
    """
    if frames.dtype != torch.float32:
        frames = frames.float()
    return frames.clamp(0.0, 1.0)

