from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional


ModelVariant = Literal["full", "tiny", "tiny_long"]
ResizeStrategy = Literal["direct", "two_step", "auto"]
DTypeStr = Literal["bf16", "fp16"]
FpsMode = Literal["source"]
FitMode = Literal["stretch", "letterbox", "max"]


SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}


@dataclass
class FlashVSRRuntimeConfig:
    """Low-level FlashVSR runtime configuration."""

    model_variant: ModelVariant = "tiny"
    flashvsr_scale: int = 2  # 2x or 4x
    device: str = "auto"
    dtype: DTypeStr = "bf16"
    enable_tiling: bool = False
    tile_size: int = 384
    tile_overlap: int = 24
    model_dir: Optional[Path] = None


@dataclass
class UpscaleJobConfig:
    """High-level video upscale configuration."""

    input_video: Path
    output_video: Path
    target_width: int
    target_height: int
    resize_strategy: ResizeStrategy = "two_step"
    fit_mode: FitMode = "stretch"
    preserve_audio: bool = True
    fps_mode: FpsMode = "source"
    temp_dir: Path = field(default_factory=lambda: Path("temp"))
    force_upscale: bool = False
    flashvsr: FlashVSRRuntimeConfig = field(default_factory=FlashVSRRuntimeConfig)


def default_model_dir() -> Path:
    """Default directory for FlashVSR model weights."""
    env = Path.cwd() / "models" / "FlashVSR"
    return env


def default_temp_dir() -> Path:
    """Default temp directory for frame/audio intermediates."""
    return Path("temp")

