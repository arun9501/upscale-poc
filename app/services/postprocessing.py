from __future__ import annotations

from pathlib import Path

import torch

from ..logger import get_logger
from ..models import UpscalePlan, BenchmarkResult
from ..utils.ffmpeg_utils import (
    extract_audio,
    mux_video_audio,
    resize_video_with_ffmpeg,
)
from ..utils.video_io import write_video_from_frames

log = get_logger(__name__)


def write_intermediate_video(
    frames: torch.Tensor,
    plan: UpscalePlan,
    fps: float,
) -> Path:
    """
    Write the FlashVSR-upscaled frames to an intermediate video.
    """
    interm = plan.temp_dir / "upscaled_intermediate.mp4"
    write_video_from_frames(frames, interm, fps=fps)
    return interm


def finalize_video(
    intermediate_video: Path,
    plan: UpscalePlan,
    preserve_audio: bool,
) -> None:
    """
    Produce the final output video according to resize strategy and audio options.
    """
    temp_dir = plan.temp_dir
    temp_dir.mkdir(parents=True, exist_ok=True)

    if plan.resize_strategy == "two_step":
        resized_video = temp_dir / "upscaled_resized.mp4"
        resize_video_with_ffmpeg(
            input_video=intermediate_video,
            output_video=resized_video,
            target_width=plan.target_width,
            target_height=plan.target_height,
        )
        video_for_mux = resized_video
    else:
        # direct: intermediate is already at final resolution
        video_for_mux = intermediate_video

    if preserve_audio:
        audio_path = temp_dir / "orig_audio.m4a"
        if extract_audio(plan.input_video, audio_path):
            mux_video_audio(video_for_mux, audio_path, plan.output_video)
        else:
            log.warning("No audio stream found; writing video without audio.")
            video_for_mux.replace(plan.output_video)
    else:
        video_for_mux.replace(plan.output_video)


def build_benchmark(
    plan: UpscalePlan,
    total_frames: int,
    total_runtime_sec: float,
) -> BenchmarkResult:
    return BenchmarkResult(
        input_resolution=(plan.source_width, plan.source_height),
        output_resolution=(plan.target_width, plan.target_height),
        model_variant=plan.flashvsr_settings.model_variant,
        device=plan.flashvsr_settings.device,
        total_frames=total_frames,
        total_runtime_sec=total_runtime_sec,
    )

