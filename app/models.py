from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

from .config import DTypeStr, ModelVariant, ResizeStrategy, FpsMode, FitMode


@dataclass
class VideoMetadata:
    """Basic video properties gathered via ffprobe."""

    width: int
    height: int
    fps: float
    frame_count: Optional[int]
    duration: Optional[float]
    path: Path
    sar_num: Optional[int] = None
    sar_den: Optional[int] = None


@dataclass
class FlashVSRSettings:
    """Resolved FlashVSR settings for a single run."""

    model_dir: Path
    model_variant: ModelVariant
    flashvsr_scale: int
    device: str
    dtype: DTypeStr
    enable_tiling: bool
    tile_size: int
    tile_overlap: int


@dataclass
class UpscalePlan:
    """
    Concrete plan for a video upscale job.

    This is derived from CLI args + validation + metadata.
    """

    input_video: Path
    output_video: Path
    temp_dir: Path
    preserve_audio: bool
    fps_mode: FpsMode
    resize_strategy: ResizeStrategy
    fit_mode: FitMode
    source_width: int
    source_height: int
    target_width: int
    target_height: int
    intermediate_width: int
    intermediate_height: int
    flashvsr_scale: int
    flashvsr_settings: FlashVSRSettings
    enable_interpolation: bool
    target_fps: Optional[float] | None
    source_sar_num: Optional[int] = None
    source_sar_den: Optional[int] = None


@dataclass
class BenchmarkResult:
    """Simple benchmark summary for a completed run."""

    input_resolution: tuple[int, int]
    output_resolution: tuple[int, int]
    model_variant: ModelVariant
    device: str
    total_frames: int
    total_runtime_sec: float

