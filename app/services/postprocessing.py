from __future__ import annotations

from pathlib import Path

import torch

from ..logger import get_logger
from ..models import UpscalePlan, BenchmarkResult
from ..utils.ffmpeg_utils import (
    extract_audio,
    mux_video_audio,
    resize_video_with_ffmpeg,
    interpolate_video_with_ffmpeg,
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

    video_for_mux = intermediate_video

    if plan.resize_strategy == "two_step":
        resized_video = temp_dir / "upscaled_resized.mp4"
        resize_video_with_ffmpeg(
            input_video=video_for_mux,
            output_video=resized_video,
            target_width=plan.target_width,
            target_height=plan.target_height,
            target_fps=plan.target_fps,
            enable_interpolation=plan.enable_interpolation,
            fit_mode=plan.fit_mode,
            sar_num=plan.source_sar_num,
            sar_den=plan.source_sar_den,
        )
        video_for_mux = resized_video
    elif plan.enable_interpolation and plan.target_fps is not None:
        # direct: intermediate is already at final resolution, but we still
        # may want to interpolate FPS without resizing.
        interpolated_video = temp_dir / "upscaled_interpolated.mp4"
        interpolate_video_with_ffmpeg(
            input_video=video_for_mux,
            output_video=interpolated_video,
            target_fps=plan.target_fps,
        )
        video_for_mux = interpolated_video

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

