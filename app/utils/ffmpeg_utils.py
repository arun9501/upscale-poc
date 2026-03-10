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
        "stream=width,height,r_frame_rate,nb_frames,duration,sample_aspect_ratio",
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

    sar_num: Optional[int] = None
    sar_den: Optional[int] = None
    sar_raw = s.get("sample_aspect_ratio")
    if sar_raw and sar_raw != "0:1" and ":" in sar_raw:
        sar_parts = sar_raw.split(":")
        if len(sar_parts) == 2:
            try:
                n, d = int(sar_parts[0]), int(sar_parts[1])
                if d > 0 and (n != 1 or d != 1):
                    sar_num, sar_den = n, d
            except ValueError:
                pass

    return VideoMetadata(
        width=width,
        height=height,
        fps=fps,
        frame_count=nb_frames,
        duration=duration,
        path=path,
        sar_num=sar_num,
        sar_den=sar_den,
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
    target_fps: Optional[float] = None,
    enable_interpolation: bool = False,
    fit_mode: str = "stretch",
    sar_num: Optional[int] = None,
    sar_den: Optional[int] = None,
) -> None:
    """
    Resize video to target resolution using ffmpeg.
    Optionally apply motion interpolation (minterpolate) to change FPS.
    When fit_mode is letterbox/max, preserves aspect ratio; SAR is applied
    so display aspect ratio is correct for sources with non-square pixels.
    """
    filters = []
    if enable_interpolation and target_fps is not None and target_fps > 0:
        filters.append(
            f"minterpolate=fps={target_fps}:mi_mode=mci:mc_mode=aobmc:vsbmc=1"
        )

    apply_sar = (
        fit_mode in ("letterbox", "max")
        and sar_num is not None
        and sar_den is not None
        and sar_den > 0
        and (sar_num != 1 or sar_den != 1)
    )
    if apply_sar:
        filters.append(f"setsar={sar_num}:{sar_den}")

    if fit_mode == "letterbox":
        # Preserve aspect ratio, then pad to exact target dimensions.
        filters.append(
            f"scale={target_width}:{target_height}:force_original_aspect_ratio=decrease:flags=lanczos"
        )
        filters.append(
            f"pad={target_width}:{target_height}:(ow-iw)/2:(oh-ih)/2:color=black"
        )
        filters.append("setsar=1")
    elif fit_mode == "max":
        # Preserve aspect ratio, scale to fit inside target (no padding).
        # Output size may be smaller than target; no quality loss from downscale.
        filters.append(
            f"scale={target_width}:{target_height}:force_original_aspect_ratio=decrease:flags=lanczos"
        )
        if apply_sar:
            filters.append("setsar=1")
    else:
        # stretch: exact target size.
        filters.append(f"scale={target_width}:{target_height}:flags=lanczos")

    vf_filter = ",".join(filters)

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_video),
        "-vf",
        vf_filter,
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-an",
    ]
    if enable_interpolation and target_fps is not None and target_fps > 0:
        cmd.extend(["-r", f"{target_fps}"])
    cmd.append(str(output_video))
    _run_subprocess(cmd)


def interpolate_video_with_ffmpeg(
    input_video: Path,
    output_video: Path,
    target_fps: float,
) -> None:
    """
    Apply motion interpolation with ffmpeg's minterpolate filter,
    preserving the original resolution.
    """
    if target_fps <= 0:
        raise ValueError("target_fps must be positive for interpolation.")

    vf_filter = f"minterpolate=fps={target_fps}:mi_mode=mci:mc_mode=aobmc:vsbmc=1"
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_video),
        "-vf",
        vf_filter,
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-an",
        "-r",
        f"{target_fps}",
        str(output_video),
    ]
    _run_subprocess(cmd)

