from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ..config import SUPPORTED_VIDEO_EXTENSIONS, ResizeStrategy, ModelVariant, DTypeStr, FitMode
from ..logger import get_logger
from ..models import FlashVSRSettings, UpscalePlan, VideoMetadata
from .file_utils import ensure_dir
from .ffmpeg_utils import probe_video

log = get_logger(__name__)


@dataclass
class ParsedCLI:
    """Minimal view of parsed CLI args required for validation."""

    input_video: Path
    output_video: Path
    model_dir: Path
    model_variant: str
    device: str
    dtype: str
    target_width: int
    target_height: int
    flashvsr_scale: int
    resize_strategy: str
    enable_tiling: bool
    tile_size: int
    tile_overlap: int
    preserve_audio: bool
    fps_mode: str
    temp_dir: Path
    force_upscale: bool
    fit_mode: str
    enable_interpolation: bool
    target_fps: Optional[float]


def _normalize_model_variant(raw: str) -> ModelVariant:
    v = raw.strip().lower().replace("-", "_")
    if v not in {"full", "tiny", "tiny_long"}:
        raise ValueError(f"Unsupported model variant '{raw}'. Use: full, tiny, tiny_long.")
    return v  # type: ignore[return-value]


def _normalize_resize_strategy(raw: str) -> ResizeStrategy:
    v = raw.strip().lower()
    if v not in {"direct", "two_step", "auto"}:
        raise ValueError("resize_strategy must be one of: direct, two_step, auto.")
    return v  # type: ignore[return-value]


def _normalize_dtype(raw: str) -> DTypeStr:
    v = raw.strip().lower()
    if v not in {"bf16", "fp16"}:
        raise ValueError("dtype must be one of: bf16, fp16.")
    return v  # type: ignore[return-value]


def _normalize_fit_mode(raw: str) -> FitMode:
    v = raw.strip().lower()
    if v not in {"stretch", "letterbox", "max"}:
        raise ValueError("fit_mode must be one of: stretch, letterbox, max.")
    return v  # type: ignore[return-value]


def validate_and_plan(cli: ParsedCLI) -> tuple[UpscalePlan, VideoMetadata]:
    """
    Validate CLI arguments and derive a concrete upscale plan.
    """
    if not cli.input_video.exists():
        raise FileNotFoundError(f"Input video does not exist: {cli.input_video}")

    if not cli.input_video.is_file():
        raise ValueError(f"Input path is not a file: {cli.input_video}")

    if not cli.output_video.parent.exists():
        ensure_dir(cli.output_video.parent)

    if cli.input_video.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError(
            f"Unsupported input extension '{cli.input_video.suffix}'. "
            f"Supported: {sorted(SUPPORTED_VIDEO_EXTENSIONS)}"
        )

    check_width = cli.target_width
    check_height = cli.target_height
    if check_width <= 0 or check_height <= 0:
        raise ValueError("target_width and target_height must be positive integers.")

    metadata = probe_video(cli.input_video)

    if metadata.frame_count is not None and metadata.frame_count < 21:
        log.warning(
            "Video has fewer than 21 frames (%d). FlashVSR may fail to initialize.",
            metadata.frame_count,
        )

    # Aspect ratio preservation (simple check; we do not override here)
    if metadata.sar_num is not None and metadata.sar_den is not None and metadata.sar_den != 0:
        src_ar = (metadata.width * metadata.sar_num) / (metadata.height * metadata.sar_den)
    else:
        src_ar = metadata.width / metadata.height
    tgt_ar = cli.target_width / cli.target_height
    if abs(src_ar - tgt_ar) > 0.05:
        log.warning(
            "Source AR (%.4f) and target AR (%.4f) differ. "
            "This may introduce letterboxing or stretching.",
            src_ar,
            tgt_ar,
        )

    # Do not upscale if already >= target unless forced
    if not cli.force_upscale:
        if metadata.width >= cli.target_width and metadata.height >= cli.target_height:
            raise ValueError(
                f"Source resolution {metadata.width}x{metadata.height} "
                f"is already >= target {cli.target_width}x{cli.target_height}. "
                f"Use --force_upscale to override."
            )

    if cli.enable_interpolation:
        if cli.target_fps is None or cli.target_fps <= 0:
            raise ValueError("When --enable_interpolation is set, --target_fps must be a positive number.")

    resize_strategy = _normalize_resize_strategy(cli.resize_strategy)
    model_variant = _normalize_model_variant(cli.model_variant)
    dtype = _normalize_dtype(cli.dtype)
    fit_mode = _normalize_fit_mode(cli.fit_mode)

    flashvsr_scale = cli.flashvsr_scale
    if flashvsr_scale not in (2, 4):
        raise ValueError("flashvsr_scale must be 2 or 4.")

    # Auto strategy: choose two_step for 720p->1080p-like cases
    if resize_strategy == "auto":
        if metadata.width == 1280 and metadata.height == 720 and cli.target_width == 1920 and cli.target_height == 1080:
            resize_strategy = "two_step"
        else:
            resize_strategy = "direct"

    # Determine intermediate resolution produced by FlashVSR
    intermediate_width = metadata.width * flashvsr_scale
    intermediate_height = metadata.height * flashvsr_scale

    if resize_strategy == "direct":
        if intermediate_width != cli.target_width or intermediate_height != cli.target_height:
            raise ValueError(
                "resize_strategy='direct' is only allowed when the target size "
                "matches the native FlashVSR output. "
                f"Got target={cli.target_width}x{cli.target_height}, "
                f"FlashVSR={intermediate_width}x{intermediate_height}."
            )

    if resize_strategy == "two_step":
        log.info(
            "Using two-step resize strategy: FlashVSR %dx -> %dx%d, then ffmpeg -> %dx%d",
            flashvsr_scale,
            intermediate_width,
            intermediate_height,
            cli.target_width,
            cli.target_height,
        )

    # Prepare temp/model dirs
    ensure_dir(cli.temp_dir)
    ensure_dir(cli.model_dir)

    flashvsr_settings = FlashVSRSettings(
        model_dir=cli.model_dir,
        model_variant=model_variant,
        flashvsr_scale=flashvsr_scale,
        device=cli.device,
        dtype=dtype,
        enable_tiling=cli.enable_tiling,
        tile_size=cli.tile_size,
        tile_overlap=cli.tile_overlap,
    )

    plan = UpscalePlan(
        input_video=cli.input_video,
        output_video=cli.output_video,
        temp_dir=cli.temp_dir,
        preserve_audio=cli.preserve_audio,
        fps_mode="source",
        resize_strategy=resize_strategy,
        fit_mode=fit_mode,
        source_width=metadata.width,
        source_height=metadata.height,
        target_width=cli.target_width,
        target_height=cli.target_height,
        intermediate_width=intermediate_width,
        intermediate_height=intermediate_height,
        flashvsr_scale=flashvsr_scale,
        flashvsr_settings=flashvsr_settings,
        enable_interpolation=cli.enable_interpolation,
        target_fps=cli.target_fps if cli.enable_interpolation else None,
        source_sar_num=metadata.sar_num,
        source_sar_den=metadata.sar_den,
    )

    log.info(
        "Upscale plan: source=%dx%d, FlashVSR=%dx%d (%dx), final=%dx%d, model=%s, device=%s",
        metadata.width,
        metadata.height,
        intermediate_width,
        intermediate_height,
        flashvsr_scale,
        cli.target_width,
        cli.target_height,
        model_variant,
        cli.device,
    )

    return plan, metadata

