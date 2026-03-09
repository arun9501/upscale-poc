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

