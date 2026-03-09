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

