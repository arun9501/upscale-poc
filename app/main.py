from __future__ import annotations

import argparse
import time
from pathlib import Path

from .logger import get_logger, configure_logging
from .services.flashvsr_runner import FlashVSRRunner
from .services.postprocessing import build_benchmark, finalize_video, write_intermediate_video
from .services.preprocessing import normalize_frames
from .utils.ffmpeg_utils import check_ffmpeg_available
from .utils.validation import ParsedCLI, validate_and_plan
from .utils.video_io import load_video_frames


log = get_logger(__name__)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="FlashVSR-based video upscaling POC (standalone, non-ComfyUI)."
    )

    parser.add_argument("--input_video", type=Path, required=True, help="Path to input video.")
    parser.add_argument("--output_video", type=Path, required=True, help="Path to output video.")
    parser.add_argument(
        "--model_dir",
        type=Path,
        default=Path("models") / "FlashVSR",
        help="Directory containing FlashVSR model weights (will be auto-downloaded if missing).",
    )
    parser.add_argument(
        "--model_variant",
        type=str,
        default="tiny",
        help="Model variant: full | tiny | tiny_long.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device string, e.g. auto | cuda:0 | cpu.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bf16",
        help="Computation dtype: bf16 | fp16.",
    )
    parser.add_argument(
        "--target_width",
        type=int,
        required=True,
        help="Target output width in pixels (final video).",
    )
    parser.add_argument(
        "--target_height",
        type=int,
        required=True,
        help="Target output height in pixels (final video).",
    )
    parser.add_argument(
        "--flashvsr_scale",
        type=int,
        default=2,
        help="Internal FlashVSR scale factor (2 or 4).",
    )
    parser.add_argument(
        "--resize_strategy",
        type=str,
        default="two_step",
        help="Resize strategy: direct | two_step | auto.",
    )
    parser.add_argument(
        "--enable_tiling",
        action="store_true",
        help="Enable tiling for low-VRAM environments.",
    )
    parser.add_argument(
        "--tile_size",
        type=int,
        default=384,
        help="Tile size (pre-upscale, before applying FlashVSR scale).",
    )
    parser.add_argument(
        "--tile_overlap",
        type=int,
        default=24,
        help="Tile overlap in pixels.",
    )
    parser.add_argument(
        "--preserve_audio",
        action="store_true",
        help="Preserve original audio in the final output video when possible.",
    )
    parser.add_argument(
        "--fps_mode",
        type=str,
        default="source",
        help="FPS handling mode. Currently only 'source' (keep input FPS) is supported.",
    )
    parser.add_argument(
        "--temp_dir",
        type=Path,
        default=Path("temp"),
        help="Temporary working directory.",
    )
    parser.add_argument(
        "--force_upscale",
        action="store_true",
        help="Force upscale even if source resolution >= target resolution.",
    )
    parser.add_argument(
        "--fit_mode",
        type=str,
        default="stretch",
        help="How to fit into target resolution: stretch | letterbox | max. "
        "letterbox preserves aspect ratio and pads to target size; "
        "max preserves aspect ratio and outputs at natural size (no downscale, no padding).",
    )
    parser.add_argument(
        "--enable_interpolation",
        action="store_true",
        help="Enable motion interpolation after upscaling to increase FPS.",
    )
    parser.add_argument(
        "--target_fps",
        type=float,
        default=None,
        help="Target FPS when interpolation is enabled (e.g. 60).",
    )

    return parser


def main(argv: list[str] | None = None) -> None:
    # Log both to stdout and to a file that can be tailed during long runs.
    configure_logging(log_file=Path("flashvsr.log"))
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    check_ffmpeg_available()

    parsed = ParsedCLI(
        input_video=args.input_video,
        output_video=args.output_video,
        model_dir=args.model_dir,
        model_variant=args.model_variant,
        device=args.device,
        dtype=args.dtype,
        target_width=args.target_width,
        target_height=args.target_height,
        flashvsr_scale=args.flashvsr_scale,
        resize_strategy=args.resize_strategy,
        enable_tiling=args.enable_tiling,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
        preserve_audio=args.preserve_audio,
        fps_mode=args.fps_mode,
        temp_dir=args.temp_dir,
        force_upscale=args.force_upscale,
        fit_mode=args.fit_mode,
        enable_interpolation=args.enable_interpolation,
        target_fps=args.target_fps,
    )

    plan, metadata = validate_and_plan(parsed)

    log.info(
        "Loading video frames from %s (resolution=%dx%d, fps=%.2f)",
        plan.input_video,
        metadata.width,
        metadata.height,
        metadata.fps,
    )

    frames, decoded_frames = load_video_frames(plan.input_video, metadata)
    frames = normalize_frames(frames)

    if decoded_frames < 21:
        # Mirror upstream behavior: explicit failure, after logging warning during validation.
        raise ValueError(f"FlashVSR needs at least 21 frames, got {decoded_frames}")

    runner = FlashVSRRunner(plan.flashvsr_settings)

    start_time = time.time()
    upscaled_frames = runner.run(frames)
    total_runtime = time.time() - start_time

    intermediate_video = write_intermediate_video(
        upscaled_frames,
        plan,
        fps=metadata.fps if metadata.fps > 0 else 24.0,
    )
    finalize_video(intermediate_video, plan, preserve_audio=plan.preserve_audio)

    benchmark = build_benchmark(
        plan=plan,
        total_frames=decoded_frames,
        total_runtime_sec=total_runtime,
    )

    log.info("=== Processing summary ===")
    log.info(
        "Input resolution: %dx%d | Output resolution: %dx%d",
        benchmark.input_resolution[0],
        benchmark.input_resolution[1],
        benchmark.output_resolution[0],
        benchmark.output_resolution[1],
    )
    log.info("Model variant: %s | Device: %s", benchmark.model_variant, benchmark.device)
    log.info("Total frames: %d | Total runtime: %.2f sec", benchmark.total_frames, benchmark.total_runtime_sec)
    if benchmark.total_runtime_sec > 0:
        log.info(
            "Approx. throughput: %.2f FPS",
            benchmark.total_frames / benchmark.total_runtime_sec,
        )


if __name__ == "__main__":
    main()

