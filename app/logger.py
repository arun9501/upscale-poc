import logging
import os
from pathlib import Path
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


def configure_logging(level: Optional[int] = None, log_file: Optional[Path] = None) -> None:
    """
    Configure root logging for the application.

    This should be called near process startup. It is safe to call
    multiple times; subsequent calls can attach a file handler.
    """
    root_logger = logging.getLogger()

    # Configure the stream handler once.
    if not root_logger.handlers:
        log_level = level if level is not None else _get_log_level()

        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        handler = logging.StreamHandler()
        handler.setFormatter(formatter)

        root_logger.setLevel(log_level)
        root_logger.addHandler(handler)

    # Optionally attach a file handler so logs can be tailed from disk.
    if log_file is not None:
        log_path = Path(log_file)

        # Avoid adding duplicate file handlers for the same path.
        for h in root_logger.handlers:
            if isinstance(h, logging.FileHandler) and Path(getattr(h, "baseFilename", "")) == log_path:
                break
        else:
            file_formatter = logging.Formatter(
                fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setFormatter(file_formatter)
            root_logger.addHandler(file_handler)


def get_logger(name: str) -> logging.Logger:
    """Return an application logger with the standard configuration."""
    configure_logging()
    return logging.getLogger(name)

