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

