# upscale-poc

## Architecture summary

- **CLI entrypoint**: `app/main.py` provides an `argparse`-based CLI that orchestrates the full pipeline.
- **Core config & models**: `app/config.py` and `app/models.py` define simple dataclasses for runtime settings, planned upscale steps, and benchmark output.
- **Utilities**: `app/utils/` contains helpers for video I/O, ffmpeg probing/muxing, filesystem handling, and input validation.
- **FlashVSR integration**: `app/services/flashvsr_runner.py` and `app/services/model_manager.py` wrap the upstream `FlashVSR` pipelines from `ComfyUI-FlashVSR`, adapting ComfyUI-specific preprocessing, padding, and tiling into a standalone service .
- **Pre/post processing**: `app/services/preprocessing.py` and `app/services/postprocessing.py` normalize frames, write intermediate videos, and handle the final resize + audio passthrough .

## Key repo assumptions being adapted

- **Source of truth**: This POC is based directly on `1038lab/ComfyUI-FlashVSR`, reusing its FlashVSR pipelines (`FlashVSRFullPipeline`, `FlashVSRTinyPipeline`, `FlashVSRTinyLongPipeline`) and model manager (`ModelManager`).
- **Model files**: Required `.safetensors` files follow the upstream names: `FlashVSR1_1.safetensors`, `Wan2.1_VAE.safetensors`, `LQ_proj_in.safetensors`, `TCDecoder.safetensors`, `Prompt.safetensors`, downloaded from `1038lab/FlashVSR` on Hugging Face.
- **Scaling constraints**: Only **2x** and **4x** scaling are supported; FlashVSR is optimized for 4x, but this POC defaults to 2x for 720p→1080p via a two-step pipeline.
- **Frame requirements**: FlashVSR requires at least **21 frames**; this is enforced with warnings in validation and a hard error before inference, mirroring the ComfyUI node.
- **Tiling & padding**: The logic for frame padding, temporal alignment, tiling, and tile blending is adapted from `AILab_FlashVSR.py` with ComfyUI-specific parts (e.g. `folder_paths`, `comfy.utils.ProgressBar`) removed or replaced with standard Python equivalents.

## Folder structure

- **`app/`**
  - **`main.py`**: CLI entrypoint for single-video inference.
  - **`config.py`**: Basic configuration types and defaults.
  - **`logger.py`**: Centralized logging configuration (`FLASHVSR_LOG_LEVEL` env var).
  - **`models.py`**: Dataclasses for `VideoMetadata`, `FlashVSRSettings`, `UpscalePlan`, and `BenchmarkResult`.
  - **`utils/`**
    - **`video_io.py`**: Frame extraction from video (OpenCV) and writing videos from frames.
    - **`ffmpeg_utils.py`**: `ffmpeg`/`ffprobe` checks, metadata probing, audio extract/mux, and high-quality resize.
    - **`validation.py`**: CLI validation, ffprobe-based inspection, and creation of a concrete `UpscalePlan`.
    - **`file_utils.py`**: Filesystem helpers for directories and cleanup.
  - **`services/`**
    - **`flashvsr_runner.py`**: Core FlashVSR runner, including padding, frame alignment, tiling, and pipeline execution.
    - **`preprocessing.py`**: Frame normalization into model-ready tensors.
    - **`postprocessing.py`**: Intermediate video writing, ffmpeg-based resize, audio passthrough, and benchmark construction.
    - **`model_manager.py`**: Thin wrapper around upstream `FlashVSR` `ModelManager` and pipeline classes.
- **`scripts/`**
  - **`run_demo.sh`**: Example shell script invoking the CLI with a 720p→1080p two-step upscale.
- **`input/`**: Place input videos here (e.g. `sample_720p.mp4`).
- **`output/`**: Upscaled output videos are written here by default.
- **`temp/`**: Temporary working directory for intermediates (frames, audio, intermediate videos).
- **`requirements.txt`**: Python dependencies including `ComfyUI-FlashVSR` from GitHub.
- **`.env.example`**: Example environment variables (logging, optional model dir).
- **`.gitignore`**: Ignores build artifacts, virtualenvs, temp, output, and models.

## Complete code for each file

### `app/logger.py`

```python
from __future__ import annotations

import logging
import os
from typing import Optional


def _get_log_level() -> int:
    """Resolve log level from environment, defaulting to INFO."""
    level_str = os.getenv("FLASHVSR_LOG_LEVEL", "INFO").upper()
    return {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL,
    }.get(level_str, logging.INFO)


def configure_logging(level: Optional[int] = None) -> None:
    """
    Configure root logging for the application.

    This should be called once near process startup.
    """
    if logging.getLogger().handlers:
        # Already configured (e.g. by environment); do not reconfigure.
        return

    log_level = level if level is not None else _get_log_level()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    handler = logging.StreamHandler()
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    root_logger.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    """Return an application logger with the standard configuration."""
    configure_logging()
    return logging.getLogger(name)
```

### `app/config.py`

```python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional


ModelVariant = Literal["full", "tiny", "tiny_long"]
ResizeStrategy = Literal["direct", "two_step", "auto"]
DTypeStr = Literal["bf16", "fp16"]
FpsMode = Literal["source"]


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
    preserve_audio: bool = True
    fps_mode: FpsMode = "source"
    temp_dir: Path = Path("temp")
    force_upscale: bool = False
    flashvsr: FlashVSRRuntimeConfig = FlashVSRRuntimeConfig()


def default_model_dir() -> Path:
    """Default directory for FlashVSR model weights."""
    env = Path.cwd() / "models" / "FlashVSR"
    return env


def default_temp_dir() -> Path:
    """Default temp directory for frame/audio intermediates."""
    return Path("temp")
```

### `app/models.py`

```python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

from .config import DTypeStr, ModelVariant, ResizeStrategy, FpsMode


@dataclass
class VideoMetadata:
    """Basic video properties gathered via ffprobe."""

    width: int
    height: int
    fps: float
    frame_count: Optional[int]
    duration: Optional[float]
    path: Path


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
    source_width: int
    source_height: int
    target_width: int
    target_height: int
    intermediate_width: int
    intermediate_height: int
    flashvsr_scale: int
    flashvsr_settings: FlashVSRSettings


@dataclass
class BenchmarkResult:
    """Simple benchmark summary for a completed run."""

    input_resolution: tuple[int, int]
    output_resolution: tuple[int, int]
    model_variant: ModelVariant
    device: str
    total_frames: int
    total_runtime_sec: float
```

### `app/utils/file_utils.py`

```python
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Iterable


def ensure_dir(path: Path) -> Path:
    """Create directory if it does not exist and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def cleanup_paths(paths: Iterable[Path]) -> None:
    """Best-effort removal of files/directories."""
    for p in paths:
        try:
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            elif p.exists():
                p.unlink(missing_ok=True)  # type: ignore[call-arg]
        except Exception:
            # Silent best-effort cleanup
            pass


def is_supported_video(path: Path, allowed_suffixes: set[str]) -> bool:
    """Return True if the file has a supported video extension."""
    return path.suffix.lower() in allowed_suffixes
```

### `app/utils/ffmpeg_utils.py`

```python
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from ..logger import get_logger
from ..models import VideoMetadata

log = get_logger(__name__)


def _run_subprocess(cmd: list[str]) -> subprocess.CompletedProcess:
    """Run a subprocess command and raise on failure."""
    log.debug("Running command: %s", " ".join(cmd))
    return subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def check_ffmpeg_available() -> None:
    """Ensure ffmpeg and ffprobe are available in PATH."""
    for bin_name in ("ffmpeg", "ffprobe"):
        if shutil.which(bin_name) is None:
            raise RuntimeError(
                f"Required binary '{bin_name}' not found in PATH. "
                f"Please install ffmpeg and ensure '{bin_name}' is available."
            )


def probe_video(path: Path) -> VideoMetadata:
    """
    Inspect video using ffprobe and return basic metadata.
    """
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,nb_frames,duration",
        "-of",
        "json",
        str(path),
    ]
    proc = _run_subprocess(cmd)
    data = json.loads(proc.stdout.decode("utf-8"))
    streams = data.get("streams") or []
    if not streams:
        raise RuntimeError(f"No video stream found in {path}")
    s = streams[0]

    width = int(s["width"])
    height = int(s["height"])

    # r_frame_rate is like "30000/1001"
    r_frame_rate = s.get("r_frame_rate", "0/1")
    num, den = r_frame_rate.split("/")
    fps = float(num) / float(den) if float(den) != 0 else 0.0

    nb_frames_raw: Optional[str] = s.get("nb_frames")
    nb_frames = int(nb_frames_raw) if nb_frames_raw and nb_frames_raw.isdigit() else None

    duration_raw = s.get("duration")
    duration = float(duration_raw) if duration_raw is not None else None

    return VideoMetadata(
        width=width,
        height=height,
        fps=fps,
        frame_count=nb_frames,
        duration=duration,
        path=path,
    )


def extract_audio(input_video: Path, audio_path: Path) -> bool:
    """
    Extract original audio stream without re-encoding.

    Returns True if audio stream was found and extracted, False otherwise.
    """
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_video),
        "-vn",
        "-acodec",
        "copy",
        str(audio_path),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        log.warning("Failed to extract audio (video may be mute): %s", proc.stderr.decode("utf-8"))
        return False
    return True


def mux_video_audio(video_path: Path, audio_path: Path, output_path: Path) -> None:
    """
    Combine video (no audio) with separate audio into final output.
    """
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(audio_path),
        "-c",
        "copy",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        str(output_path),
    ]
    _run_subprocess(cmd)


def resize_video_with_ffmpeg(
    input_video: Path,
    output_video: Path,
    target_width: int,
    target_height: int,
) -> None:
    """
    Resize video to exact target resolution using ffmpeg.
    """
    scale_filter = f"scale={target_width}:{target_height}:flags=lanczos"
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_video),
        "-vf",
        scale_filter,
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-an",
        str(output_video),
    ]
    _run_subprocess(cmd)
```

### `app/utils/video_io.py`

```python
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
```

### `app/utils/validation.py`

```python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..config import SUPPORTED_VIDEO_EXTENSIONS, ResizeStrategy, ModelVariant, DTypeStr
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


def _normalize_model_variant(raw: str) -> ModelVariant:
    v = raw.strip().lower().replace("-", "_")
    if v not in {"full", "tiny", "tiny_long"}:
        raise ValueError(f"Unsupported model variant '{raw}'. Use: full, tiny, tiny_long.")
    return v as ModelVariant  # type: ignore[return-value]


def _normalize_resize_strategy(raw: str) -> ResizeStrategy:
    v = raw.strip().lower()
    if v not in {"direct", "two_step", "auto"}:
        raise ValueError("resize_strategy must be one of: direct, two_step, auto.")
    return v as ResizeStrategy  # type: ignore[return-value]


def _normalize_dtype(raw: str) -> DTypeStr:
    v = raw.strip().lower()
    if v not in {"bf16", "fp16"}:
        raise ValueError("dtype must be one of: bf16, fp16.")
    return v as DTypeStr  # type: ignore[return-value]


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

    resize_strategy = _normalize_resize_strategy(cli.resize_strategy)
    model_variant = _normalize_model_variant(cli.model_variant)
    dtype = _normalize_dtype(cli.dtype)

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
        source_width=metadata.width,
        source_height=metadata.height,
        target_width=cli.target_width,
        target_height=cli.target_height,
        intermediate_width=intermediate_width,
        intermediate_height=intermediate_height,
        flashvsr_scale=flashvsr_scale,
        flashvsr_settings=flashvsr_settings,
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
```

### `app/services/model_manager.py`

```python
from __future__ import annotations

from pathlib import Path

import torch

from FlashVSR import ModelManager, FlashVSRFullPipeline, FlashVSRTinyPipeline, FlashVSRTinyLongPipeline  # type: ignore[import]
from FlashVSR.models.TCDecoder import build_tcdecoder  # type: ignore[import]
from FlashVSR.models.utils import Buffer_LQ4x_Proj, clean_vram  # type: ignore[import]
from safetensors.torch import load_file

from ..logger import get_logger
from ..models import FlashVSRSettings

log = get_logger(__name__)


class FlashVSRModelManager:
    """
    Thin wrapper around the upstream FlashVSR ModelManager and pipelines.

    This isolates all direct dependencies on the ComfyUI-FlashVSR / FlashVSR
    implementation so that the rest of the app can remain clean.
    """

    def __init__(self, settings: FlashVSRSettings) -> None:
        self.settings = settings
        self._pipe = None

    @property
    def device(self) -> torch.device:
        dev_str = self.settings.device
        if dev_str == "auto":
            if torch.cuda.is_available():
                dev_str = "cuda:0"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                dev_str = "mps"
            else:
                dev_str = "cpu"
        if dev_str.startswith("cuda"):
            torch.cuda.set_device(dev_str)
        return torch.device(dev_str)

    @property
    def torch_dtype(self) -> torch.dtype:
        if self.settings.dtype == "bf16":
            return torch.bfloat16
        return torch.float16

    def _init_pipeline(self) -> None:
        if self._pipe is not None:
            return

        model_dir: Path = self.settings.model_dir

        ckpt = model_dir / "FlashVSR1_1.safetensors"
        vae = model_dir / "Wan2.1_VAE.safetensors"
        lq = model_dir / "LQ_proj_in.safetensors"
        tcd = model_dir / "TCDecoder.safetensors"
        prompt = model_dir / "Prompt.safetensors"

        for p in (ckpt, vae, lq, tcd, prompt):
            if not p.exists():
                raise FileNotFoundError(
                    f"Required FlashVSR model file not found: {p}. "
                    f"Run with auto-download enabled or place weights manually from 1038lab/FlashVSR."
                )

        mm = ModelManager(torch_dtype=self.torch_dtype, device="cpu")

        mode = self.settings.model_variant
        if mode == "full":
            mm.load_models([str(ckpt), str(vae)])
            pipe = FlashVSRFullPipeline.from_model_manager(mm, device=str(self.device))
            # Encoder is unused in this integration
            pipe.vae.model.encoder = None
            pipe.vae.model.conv1 = None
        elif mode == "tiny":
            mm.load_models([str(ckpt)])
            pipe = FlashVSRTinyPipeline.from_model_manager(mm, device=str(self.device))
        else:  # tiny_long
            mm.load_models([str(ckpt)])
            pipe = FlashVSRTinyLongPipeline.from_model_manager(mm, device=str(self.device))

        pipe.TCDecoder = build_tcdecoder([512, 256, 128, 128], str(self.device), self.torch_dtype, 16 + 768)
        pipe.TCDecoder.load_state_dict(load_file(str(tcd), device=str(self.device)), strict=False)
        pipe.TCDecoder.clean_mem()

        pipe.denoising_model().LQ_proj_in = Buffer_LQ4x_Proj(3, 1536, 1).to(self.device, self.torch_dtype)
        if lq.exists():
            lq_state_dict = load_file(str(lq), device="cpu")
            cleaned_state_dict = {}
            prefix = "LQ_proj_in."
            for k, v in lq_state_dict.items():
                if k.startswith(prefix):
                    cleaned_state_dict[k[len(prefix) :] ] = v
                else:
                    cleaned_state_dict[k] = v
            pipe.denoising_model().LQ_proj_in.load_state_dict(cleaned_state_dict, strict=True)

        pipe.denoising_model().LQ_proj_in.to(self.device)
        pipe.to(self.device, self.torch_dtype)
        pipe.enable_vram_management(num_persistent_param_in_dit=None)
        pipe.init_cross_kv(prompt_path=str(prompt))
        pipe.load_models_to_device(["dit", "vae"])

        self._pipe = pipe

    def get_pipeline(self):
        """Return an initialized FlashVSR pipeline."""
        self._init_pipeline()
        assert self._pipe is not None
        return self._pipe

    def cleanup(self) -> None:
        """Release VRAM resources."""
        self._pipe = None
        clean_vram()
```

### `app/services/flashvsr_runner.py`

```python
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from einops import rearrange
from huggingface_hub import snapshot_download

from FlashVSR.models.utils import clean_vram  # type: ignore[import]

from ..logger import get_logger
from ..models import FlashVSRSettings
from .model_manager import FlashVSRModelManager

log = get_logger(__name__)


def _repeat_last_frame(frames: torch.Tensor, repeat_count: int) -> torch.Tensor:
    if repeat_count <= 0:
        return frames
    repeats = [repeat_count] + [1 for _ in range(frames.ndim - 1)]
    tail = frames[-1:].repeat(*repeats)
    return torch.cat([frames, tail], dim=0)


def _pad_video_sequence(frames: torch.Tensor) -> tuple[torch.Tensor, int]:
    """
    Match the padding logic from AILab_FlashVSR.
    """
    frames = _repeat_last_frame(frames, 2)
    added_frames = 0
    remainder = (frames.shape[0] - 5) % 8
    if remainder != 0:
        added_frames = 8 - remainder
        frames = _repeat_last_frame(frames, added_frames)
    return frames, added_frames


def _adjust_frame_count(result: torch.Tensor, expected_frames: int) -> torch.Tensor:
    if result.shape[0] != expected_frames:
        log.warning(
            "Output frames (%d) != input frames (%d). Truncating/padding output.",
            result.shape[0],
            expected_frames,
        )
        if result.shape[0] > expected_frames:
            result = result[:expected_frames]
        else:
            padding = torch.zeros(
                expected_frames - result.shape[0],
                *result.shape[1:],
                dtype=result.dtype,
            )
            if result.shape[0] > 0:
                padding[...] = result[-1]
            result = torch.cat((result, padding), dim=0)
    return result


def _restore_video_sequence(
    result: torch.Tensor,
    added_frames: int,
    expected_frames: int,
) -> torch.Tensor:
    if added_frames > 0 and result.shape[0] > added_frames:
        log.info("Removed %d padded frame(s) from the end.", added_frames)
        result = result[:-added_frames]
    if result.shape[0] <= 2:
        log.warning(
            "FlashVSR returned fewer than 3 frames after padding removal; using fallback trimming."
        )
        return _adjust_frame_count(result, expected_frames)
    result = result[2:]
    log.info("Removed the first 2 frames duplicated internally by FlashVSR.")
    return _adjust_frame_count(result, expected_frames)


def compute_dims(w: int, h: int, scale: int, align: int = 128) -> tuple[int, int, int, int]:
    sw, sh = w * scale, h * scale
    tw = math.ceil(sw / align) * align
    th = math.ceil(sh / align) * align
    return sw, sh, tw, th


def align_frames(n: int) -> int:
    return 0 if n < 1 else ((n - 1) // 8) * 8 + 1


def prepare_video(
    frames: torch.Tensor,
    scale: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, int, int, int, int, int]:
    """
    Prepare input frames for FlashVSR, following the upstream implementation.

    frames: (N, H, W, C) in [0,1], RGB.
    """
    n, h, w, c = frames.shape
    sw, sh, tw, th = compute_dims(w, h, scale)

    num_padded = n + 4
    aligned = align_frames(num_padded)
    if aligned == 0:
        raise ValueError(f"FlashVSR needs at least 21 frames, got {n}")

    processed = []
    for i in range(aligned):
        if i < 2:
            idx = 0
        elif i > n + 1:
            idx = n - 1
        else:
            idx = i - 2

        frame = frames[idx].permute(2, 0, 1).unsqueeze(0)
        upscaled = F.interpolate(frame, size=(sh, sw), mode="bicubic", align_corners=False)

        pad_h, pad_w = th - sh, tw - sw
        if pad_h > 0 or pad_w > 0:
            upscaled = F.pad(upscaled, (0, pad_w, 0, pad_h), mode="replicate")

        normalized = upscaled * 2.0 - 1.0
        processed.append(normalized.squeeze(0).to(dtype).cpu())

    video = torch.stack(processed, 0).permute(1, 0, 2, 3).unsqueeze(0)
    return video, th, tw, aligned, sh, sw


def to_frames(video: torch.Tensor) -> torch.Tensor:
    """Convert FlashVSR output tensor back to (N, H, W, C) in [0,1]."""
    v = video.squeeze(0)
    v = rearrange(v, "C F H W -> F H W C")
    return (v.float() + 1.0) / 2.0


def calc_tiles(h: int, w: int, size: int, overlap: int) -> list[tuple[int, int, int, int]]:
    tiles = []
    stride = size - overlap
    rows = math.ceil((h - overlap) / stride)
    cols = math.ceil((w - overlap) / stride)

    for r in range(rows):
        for c in range(cols):
            y1, x1 = r * stride, c * stride
            y2, x2 = min(y1 + size, h), min(x1 + size, w)

            if y2 - y1 < size:
                y1 = max(0, y2 - size)
            if x2 - x1 < size:
                x1 = max(0, x2 - size)

            tiles.append((x1, y1, x2, y2))
    return tiles


def make_mask(h: int, w: int, overlap: int) -> torch.Tensor:
    mask = torch.ones(1, 1, h, w)
    ramp = torch.linspace(0, 1, overlap)

    mask[:, :, :, :overlap] *= ramp.view(1, 1, 1, -1)
    mask[:, :, :, -overlap:] *= ramp.flip(0).view(1, 1, 1, -1)
    mask[:, :, :overlap, :] *= ramp.view(1, 1, -1, 1)
    mask[:, :, -overlap:, :] *= ramp.flip(0).view(1, 1, -1, 1)
    return mask


@dataclass
class FlashVSRRunner:
    """
    High-level runner that wraps the upstream FlashVSR pipeline
    with the ComfyUI-style preprocessing/tiling logic.
    """

    settings: FlashVSRSettings

    def __post_init__(self) -> None:
        self._model_manager = FlashVSRModelManager(self.settings)

    def _ensure_models(self) -> None:
        """
        Ensure required model files are present; auto-download from Hugging Face
        if they are missing, following the ComfyUI-FlashVSR implementation.
        """
        model_dir = self.settings.model_dir
        model_dir.mkdir(parents=True, exist_ok=True)

        required_files = [
            "FlashVSR1_1.safetensors",
            "Wan2.1_VAE.safetensors",
            "LQ_proj_in.safetensors",
            "TCDecoder.safetensors",
            "Prompt.safetensors",
        ]

        missing = [f for f in required_files if not (model_dir / f).exists()]
        if not missing:
            log.info("All required FlashVSR models present in %s", model_dir)
            return

        log.info(
            "Missing FlashVSR models (%s). Downloading from 1038lab/FlashVSR...",
            ", ".join(missing),
        )
        snapshot_download(
            repo_id="1038lab/FlashVSR",
            local_dir=str(model_dir),
            local_dir_use_symlinks=False,
            resume_download=True,
        )

        still_missing = [f for f in required_files if not (model_dir / f).exists()]
        if still_missing:
            raise FileNotFoundError(
                f"Failed to find FlashVSR model files after download: {', '.join(still_missing)}"
            )

    def _run_full(
        self,
        frames: torch.Tensor,
        pipe,
        scale: int,
        seed: int,
    ) -> torch.Tensor:
        vid, th, tw, nf, sh, sw = prepare_video(frames, scale, self._model_manager.torch_dtype)

        if "long" not in pipe.__class__.__name__.lower():
            vid = vid.to(self._model_manager.device)

        out = pipe(
            prompt="",
            negative_prompt="",
            cfg_scale=1.0,
            num_inference_steps=1,
            seed=seed,
            tiled=True,
            LQ_video=vid,
            num_frames=nf,
            height=th,
            width=tw,
            is_full_block=False,
            if_buffer=True,
            topk_ratio=2.0 * 768 * 1280 / (th * tw),
            kv_ratio=2.0,
            local_range=11,
            color_fix=True,
            unload_dit=False,
        )

        res = to_frames(out).cpu()[: frames.shape[0], :sh, :sw, :]
        return res

    def _run_tiled(
        self,
        frames: torch.Tensor,
        pipe,
        scale: int,
        seed: int,
    ) -> torch.Tensor:
        n, h, w, c = frames.shape
        nf = align_frames(n + 4) - 4
        oh, ow = h * scale, w * scale

        canvas = torch.zeros((nf, oh, ow, c), dtype=torch.float32)
        weights = torch.zeros_like(canvas)
        tiles = calc_tiles(h, w, self.settings.tile_size, self.settings.tile_overlap)

        for i, (x1, y1, x2, y2) in enumerate(tiles):
            log.info("Processing tile %d/%d", i + 1, len(tiles))
            tf = frames[:, y1:y2, x1:x2, :]
            tv_tensor, th, tw, tnf, tsh, tsw = prepare_video(
                tf,
                scale,
                self._model_manager.torch_dtype,
            )

            if "long" not in pipe.__class__.__name__.lower():
                tv_tensor = tv_tensor.to(self._model_manager.device)

            tout = pipe(
                prompt="",
                negative_prompt="",
                cfg_scale=1.0,
                num_inference_steps=1,
                seed=seed,
                tiled=True,
                LQ_video=tv_tensor,
                num_frames=tnf,
                height=th,
                width=tw,
                is_full_block=False,
                if_buffer=True,
                topk_ratio=2.0 * 768 * 1280 / (th * tw),
                kv_ratio=2.0,
                local_range=11,
                color_fix=True,
                unload_dit=False,
            )

            tres = to_frames(tout).cpu()[:nf, :tsh, :tsw, :]

            ah, aw = tres.shape[1], tres.shape[2]
            mask = make_mask(ah, aw, min(self.settings.tile_overlap * scale, ah // 4, aw // 4)).permute(
                0, 2, 3, 1
            )

            oy1, ox1 = y1 * scale, x1 * scale
            oy2, ox2 = min(oy1 + ah, oh), min(ox1 + aw, ow)
            ath, atw = oy2 - oy1, ox2 - ox1

            tres = tres[:, :ath, :atw, :]
            mask = mask[:, :ath, :atw, :]

            canvas[:, oy1:oy2, ox1:ox2, :] += tres * mask
            weights[:, oy1:oy2, ox1:ox2, :] += mask

            del tv_tensor, tout, tres
            if (i + 1) % 4 == 0 or i == len(tiles) - 1:
                clean_vram()

        weights[weights == 0] = 1.0
        return canvas / weights

    def run(self, frames: torch.Tensor, seed: int = 1) -> torch.Tensor:
        """
        Run FlashVSR on frames.

        frames: (N, H, W, C) in [0,1] RGB.
        """
        n, _, _, _ = frames.shape
        if n < 21:
            raise ValueError(f"FlashVSR needs at least 21 frames, got {n}")

        self._ensure_models()
        original_frame_count = n

        frames_padded, added_frames = _pad_video_sequence(frames)
        if frames_padded.shape[0] != original_frame_count:
            log.info(
                "Extended sequence for FlashVSR: %d -> %d frames",
                original_frame_count,
                frames_padded.shape[0],
            )

        pipe = self._model_manager.get_pipeline()

        if self.settings.enable_tiling:
            result = self._run_tiled(frames_padded, pipe, self.settings.flashvsr_scale, seed)
        else:
            result = self._run_full(frames_padded, pipe, self.settings.flashvsr_scale, seed)

        self._model_manager.cleanup()
        clean_vram()

        result = _restore_video_sequence(result, added_frames, original_frame_count)
        return result
```

### `app/services/preprocessing.py`

```python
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
```

### `app/services/postprocessing.py`

```python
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
```

### `app/main.py`

```python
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

    return parser


def main(argv: list[str] | None = None) -> None:
    configure_logging()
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
```

### `scripts/run_demo.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

INPUT_VIDEO="${PROJECT_ROOT}/input/sample_720p.mp4"
OUTPUT_DIR="${PROJECT_ROOT}/output"
mkdir -p "${OUTPUT_DIR}"

echo "Running FlashVSR POC demo..."

python -m app.main \
  --input_video "${INPUT_VIDEO}" \
  --output_video "${OUTPUT_DIR}/sample_1080p_two_step.mp4" \
  --model_dir "${PROJECT_ROOT}/models/FlashVSR" \
  --model_variant tiny \
  --device auto \
  --dtype bf16 \
  --target_width 1920 \
  --target_height 1080 \
  --flashvsr_scale 2 \
  --resize_strategy two_step \
  --enable_tiling \
  --tile_size 384 \
  --tile_overlap 24 \
  --preserve_audio \
  --fps_mode source \
  --temp_dir "${PROJECT_ROOT}/temp"

echo "Demo finished. Output saved to ${OUTPUT_DIR}"
```

### `requirements.txt`

```text
torch>=2.0.0
torchvision>=0.15.0
einops>=0.6.0
numpy>=1.24.0
Pillow>=9.5.0
safetensors>=0.4.0
huggingface_hub>=0.19.0
tqdm>=4.65.0
opencv-python>=4.8.0

# FlashVSR integration (ComfyUI-FlashVSR provides the FlashVSR package used here)
ComfyUI-FlashVSR @ git+https://github.com/1038lab/ComfyUI-FlashVSR.git
```

### `.gitignore`

```text
__pycache__/
*.pyc
*.pyo
*.pyd
.Python
.DS_Store

env/
.venv/
venv/

logs/
temp/
output/
models/

.env
```

### `.env.example`

```text
# Example environment variables for FlashVSR POC

# Log level: DEBUG, INFO, WARNING, ERROR, CRITICAL
FLASHVSR_LOG_LEVEL=INFO

# Optional: override model directory (otherwise CLI/model_dir is used)
# FLASHVSR_MODEL_DIR=/path/to/models/FlashVSR
```

## Project overview

- **Goal**: Provide a **standalone Python POC** for FlashVSR-based video upscaling, derived from the `ComfyUI-FlashVSR` custom node but usable **outside ComfyUI**.
- **Core pipeline**:
  - Load video and metadata.
  - Extract frames into tensors.
  - Preprocess frames (padding, alignment) to match FlashVSR requirements.
  - Run FlashVSR inference (Full / Tiny / Tiny Long, with optional tiling).
  - Write an intermediate upscaled video.
  - Optionally downscale that intermediate video with ffmpeg to an exact target resolution.
  - Reattach/preserve original audio when requested.

This POC does **inference only**: no training, no UI, and no ComfyUI workflow graph.

## Why this POC is based on ComfyUI-FlashVSR

- The `ComfyUI-FlashVSR` repo wraps the official FlashVSR model into a ComfyUI node, including:
  - Model download & management.
  - Padding and frame-count handling.
  - Tiling logic for low VRAM.
  - Audio passthrough semantics in the context of ComfyUI.
- Rather than re-inventing these patterns, this POC:
  - Reuses the **exact model filenames** and Hugging Face snapshot strategy.
  - Adapts **frame preparation, padding, and tiling** logic into a pure-Python service.
  - Removes dependencies on `folder_paths`, `comfy.utils`, and ComfyUI-specific `IMAGE`/`AUDIO` types.

The result is a CLI-friendly, modular project you can integrate into other Python workflows or AWS deployments.

## Limitations of adapting a ComfyUI custom node

- **Model internals and pipelines**: The core FlashVSR implementation (`FlashVSR` package) is treated as a black box, imported from `ComfyUI-FlashVSR`. If that API changes upstream, this POC may require minor updates.
- **Frame count**: The requirement for **≥21 frames** is preserved; very short clips will fail early.
- **Hyperparameters**: Many advanced tuning knobs from the ComfyUI advanced node (e.g. explicit `speed_optimization`, `quality_boost`) are fixed to safe defaults rather than fully exposed.
- **FP32 / CPU paths**: The focus is on GPU (`cuda`/`mps`) with BF16/FP16; CPU runs will be very slow and are not heavily optimized.
- **Exact parity**: While the core logic aligns with `AILab_FlashVSR`, this is intentionally a **best-effort POC**, not a byte-for-byte reimplementation of every ComfyUI behavior.

## Supported model variants

- **Full (Best Quality)**: `--model_variant full`
  - Uses the full FlashVSR VAE + main diffusion model.
  - Highest quality and highest VRAM requirements.
- **Tiny (Fast)**: `--model_variant tiny`
  - Balanced quality and speed; good default for many use cases.
- **Tiny Long (Low VRAM)**: `--model_variant tiny_long`
  - Optimized for long videos and constrained VRAM; slightly slower but more memory efficient.

These map directly onto the pipelines:

- `FlashVSRFullPipeline`
- `FlashVSRTinyPipeline`
- `FlashVSRTinyLongPipeline`

## Model files required

Placed in `--model_dir` (default `models/FlashVSR`):

- `FlashVSR1_1.safetensors` – main FlashVSR diffusion model (v1.1).
- `Wan2.1_VAE.safetensors` – video VAE.
- `LQ_proj_in.safetensors` – low-quality projection buffer.
- `TCDecoder.safetensors` – Tiny/Full temporal decoder.
- `Prompt.safetensors` – prompt-related weights used for internal conditioning.

On first run, this POC will automatically download missing files from Hugging Face:

- Repository: `1038lab/FlashVSR`

If automatic download fails, you can manually download the files from Hugging Face and place them into your model directory.

## Setup steps

1. **Create a virtual environment**

```bash
cd /path/to/project
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

2. **Install dependencies**

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This will also install `ComfyUI-FlashVSR` from GitHub, which provides the `FlashVSR` Python package used by this POC.

3. **Install ffmpeg**

- Ensure `ffmpeg` and `ffprobe` are installed and on your `PATH`.
- On macOS (Homebrew):

```bash
brew install ffmpeg
```

4. **Create basic folders**

```bash
mkdir -p input output temp models/FlashVSR
```

5. **Optional: configure logging**

Copy `.env.example` to `.env` and adjust:

```bash
cp .env.example .env
```

## Installation steps (summary)

- **Python**: 3.10+
- **Pip dependencies**: `torch`, `opencv-python`, `einops`, `safetensors`, `huggingface_hub`, etc.
- **System tools**: `ffmpeg`, `ffprobe`.
- **FlashVSR code**: upstream `ComfyUI-FlashVSR` installed manually from a local clone (see next section).

## Installing ComfyUI-FlashVSR (required for this POC)

This project uses the upstream `FlashVSR` Python package provided by `1038lab/ComfyUI-FlashVSR`.
On modern `setuptools` versions, installing directly from Git can fail with:

> error: Multiple top-level packages discovered in a flat-layout: ['FlashVSR', 'example_workflows'].

To avoid this and keep installs reproducible, the recommended approach is:

- **Fork** `1038lab/ComfyUI-FlashVSR` under your own GitHub account/organization.
- **Patch** its `pyproject.toml` once to explicitly declare the `FlashVSR` package.
- **Point** this repo's `requirements.txt` at your fork so `pip install -r requirements.txt` just works.

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
```

Then install this repo's core dependencies (FlashVSR will be wired in after you set up your fork):

```bash
pip install -r requirements.txt
```

### 2. Fork and patch ComfyUI-FlashVSR

1. On GitHub, fork `1038lab/ComfyUI-FlashVSR` to your own account (e.g. `https://github.com/<your-github-username>/ComfyUI-FlashVSR`).
2. In your fork, edit `pyproject.toml` and append the following at the end of the file:

```toml
[build-system]
requires = ["setuptools>=61", "wheel"]
build-backend = "setuptools.build_meta"

[tool.setuptools]
packages = ["FlashVSR"]
```

This tells `setuptools` to build a distribution containing only the `FlashVSR` package
and avoids the "multiple top-level packages" flat-layout error.

### 3. Point `requirements.txt` at your fork

In this repo's `requirements.txt`, replace `<your-github-username>` in the commented
FlashVSR line with your actual GitHub username or organization, and then uncomment it:

```text
ComfyUI-FlashVSR @ git+https://github.com/<your-github-username>/ComfyUI-FlashVSR.git
```

After that, reinstall dependencies:

```bash
pip install -r requirements.txt
```

You can verify that the package is importable with:

```bash
python -c "import FlashVSR; print(FlashVSR.__file__)"
```

If that command prints a path (no error), your FlashVSR integration is ready and
you can run the CLI or `scripts/run_demo.sh` as documented below.

### 4. Alternative: local clone (no fork)

If you prefer not to fork, you can still install from a local clone instead
of wiring it into `requirements.txt`:

```bash
git clone https://github.com/1038lab/ComfyUI-FlashVSR.git
cd ComfyUI-FlashVSR
# append the same [build-system] and [tool.setuptools] block to pyproject.toml
pip install .
```

The rest of the setup and verification is the same as above.

## How to place or download models

### Automatic download (recommended)

- The first time you run the CLI, it will:
  - Check for `FlashVSR1_1.safetensors`, `Wan2.1_VAE.safetensors`, `LQ_proj_in.safetensors`, `TCDecoder.safetensors`, `Prompt.safetensors` in `--model_dir`.
  - Use `huggingface_hub.snapshot_download` to fetch them from `1038lab/FlashVSR` if missing.

### Manual placement

1. Visit the Hugging Face repository `1038lab/FlashVSR`.
2. Download the `.safetensors` files listed above.
3. Place them into your chosen `model_dir` (e.g. `models/FlashVSR`).
4. Run the CLI and it will skip auto-download when it finds all required files.

## How to run 720p → 1080p conversion

Assuming:

- Input: `input/sample_720p.mp4` at `1280x720`.
- Goal: `1920x1080` output.
- Strategy: **two-step**: FlashVSR 2x (to ~2560x1440) + ffmpeg downscale to 1080p.

```bash
python -m app.main \
  --input_video input/sample_720p.mp4 \
  --output_video output/sample_1080p_two_step.mp4 \
  --model_dir models/FlashVSR \
  --model_variant tiny \
  --device auto \
  --dtype bf16 \
  --target_width 1920 \
  --target_height 1080 \
  --flashvsr_scale 2 \
  --resize_strategy two_step \
  --enable_tiling \
  --tile_size 384 \
  --tile_overlap 24 \
  --preserve_audio \
  --fps_mode source \
  --temp_dir temp
```

## Why 720p → 1080p uses two-step scaling

- FlashVSR supports **2x** and **4x** native scaling only; there is no 1.5x mode.
- Directly targeting 1080p from 720p would require 1.5x scaling, which is **not supported**.
- The safest high-quality approach is:
  - 720p (1280x720) → **2x with FlashVSR** → ~2560x1440 (aligned and padded internally).
  - Then **downscale via ffmpeg** to 1920x1080 with a high-quality filter (`lanczos`).

This honors the model’s constraints while delivering the requested 1080p output.

## GPU / VRAM guidance

- **Full model (`--model_variant full`)**:
  - Best visual quality.
  - Requires significantly more VRAM (recommendation: ≥16 GB for 4x on HD content).
- **Tiny (`--model_variant tiny`)**:
  - Good balance between quality and speed.
  - Practical for many consumer GPUs (8–12 GB) at 2x on 720p/1080p.
- **Tiny Long (`--model_variant tiny_long`)**:
  - Best choice for low-VRAM or long videos.
  - Works better with tiling:
    - `--enable_tiling`
    - `--tile_size` around 384–512
    - `--tile_overlap` around 24–64

If you hit CUDA OOM errors:

- Enable tiling (`--enable_tiling`).
- Reduce `--tile_size`.
- Ensure no other heavy GPU processes are running.

## Troubleshooting

- **`ffmpeg` / `ffprobe` not found**:
  - Install ffmpeg and ensure it is on your `PATH`.
  - The app will fail early if these binaries are missing.

- **`FileNotFoundError` for model files**:
  - Ensure `--model_dir` points to the directory containing the FlashVSR `.safetensors`.
  - Check that auto-download succeeded; otherwise download from `1038lab/FlashVSR` manually.

- **`FlashVSR needs at least 21 frames`**:
  - Your video is too short; FlashVSR’s temporal initialization cannot proceed.
  - Use a longer clip or pad the video externally.

- **OOM / CUDA memory errors**:
  - Switch to `--model_variant tiny_long`.
  - Enable `--enable_tiling` and reduce `--tile_size`.
  - Consider using 2x scale (`--flashvsr_scale 2`) instead of 4x for heavy content.

- **Aspect ratio warnings**:
  - The app warns if input and target aspect ratios differ significantly.
  - This is expected if you intentionally change aspect ratio; otherwise, adjust `target_width`/`target_height`.

## Next steps for AWS deployment

- **Containerization**:
  - Build a Docker image that:
    - Installs system dependencies (`ffmpeg`, CUDA drivers or base image).
    - Installs Python dependencies from `requirements.txt`.
    - Mounts a persistent volume for `models/FlashVSR` to avoid re-downloading.

- **Batch processing service**:
  - Wrap `app.main` in a simple entrypoint script or API (e.g. FastAPI) that:
    - Accepts an S3 URI for input and output.
    - Downloads the input video locally, runs the CLI logic programmatically, uploads the result.

- **GPU-aware scheduling**:
  - Use AWS services like **ECS with GPU instances** or **EKS** to schedule jobs on GPU nodes.
  - Set `--device auto` inside containers so CUDA devices are discovered automatically.

- **Monitoring & scaling**:
  - Log benchmark summaries to CloudWatch (or similar) to track runtime, throughput, and failures.
  - Use this data to tune tile sizes, model variants, and instance types for cost/performance.

## Example commands

- **720p → 1080p using two-step strategy**:

```bash
python -m app.main \
  --input_video input/sample_720p.mp4 \
  --output_video output/sample_1080p_two_step.mp4 \
  --model_dir models/FlashVSR \
  --model_variant tiny \
  --device auto \
  --dtype bf16 \
  --target_width 1920 \
  --target_height 1080 \
  --flashvsr_scale 2 \
  --resize_strategy two_step \
  --enable_tiling \
  --tile_size 384 \
  --tile_overlap 24 \
  --preserve_audio \
  --fps_mode source \
  --temp_dir temp
```

- **2x direct upscale output** (e.g. 720p → 1440p):

```bash
python -m app.main \
  --input_video input/sample_720p.mp4 \
  --output_video output/sample_1440p_direct.mp4 \
  --model_dir models/FlashVSR \
  --model_variant full \
  --device auto \
  --dtype bf16 \
  --target_width 2560 \
  --target_height 1440 \
  --flashvsr_scale 2 \
  --resize_strategy direct \
  --fps_mode source \
  --temp_dir temp \
  --preserve_audio
```

- **Low VRAM mode with tiling enabled**:

```bash
python -m app.main \
  --input_video input/sample_720p.mp4 \
  --output_video output/sample_1080p_low_vram.mp4 \
  --model_dir models/FlashVSR \
  --model_variant tiny_long \
  --device auto \
  --dtype bf16 \
  --target_width 1920 \
  --target_height 1080 \
  --flashvsr_scale 2 \
  --resize_strategy two_step \
  --enable_tiling \
  --tile_size 320 \
  --tile_overlap 32 \
  --preserve_audio \
  --fps_mode source \
  --temp_dir temp
```

## Known limitations

- **Short clips (<21 frames)** are not supported due to FlashVSR’s initialization requirements.
- **Only 2x and 4x native scaling** are supported; intermediate scales (e.g. 1.5x) require the two-step strategy.
- **Limited FPS control**: currently, the FPS is preserved from the source (`--fps_mode source`); custom FPS modes are not yet exposed.
- **No distributed/multi-GPU support**: the POC targets single-GPU or single-device setups; scaling beyond that would require deeper integration with upstream distributed features.

## AWS-ready next steps

- **Package as a library**:
  - Expose a clean Python API, e.g. `from app.main import main` or higher-level `run_upscale(config)` wrapper for reuse in services.
- **Build a Docker image**:
  - Base image: official CUDA runtime or DLAMI container.
  - Install `ffmpeg`, `requirements.txt`, and the POC code.
  - Pre-warm the model cache in a separate build step if desired.
- **Create an AWS Batch or ECS job definition**:
  - Command: `python -m app.main ...` with environment variables for S3 input/output paths.
  - Mount or sync `models/FlashVSR` via EFS or S3 on container startup.
- **Add observability**:
  - Emit the benchmark summary (resolution, model variant, device, frames, runtime) to logs or metrics so you can tune instance types and tile sizes over time.

