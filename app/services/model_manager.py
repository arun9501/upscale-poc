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

