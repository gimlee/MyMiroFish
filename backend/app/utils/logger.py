"""
Centralized logging configuration for backend.
"""

import logging
import os
import sys
from datetime import datetime
from logging.handlers import RotatingFileHandler

LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "logs")
_ROOT_CONFIGURED = False


def _normalize_level(level: int | str | None) -> int:
    if isinstance(level, int):
        return level
    if isinstance(level, str):
        resolved = getattr(logging, level.upper(), None)
        if isinstance(resolved, int):
            return resolved
    return logging.INFO


def _ensure_utf8_stdout() -> None:
    if sys.platform == "win32":
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _build_handlers(level: int) -> tuple[logging.Handler, logging.Handler]:
    file_fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)s [%(name)s.%(funcName)s:%(lineno)d] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    log_filename = datetime.now().strftime("%Y-%m-%d") + ".log"
    file_handler = RotatingFileHandler(
        os.path.join(LOG_DIR, log_filename),
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(file_fmt)

    _ensure_utf8_stdout()
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(console_fmt)

    return file_handler, console_handler


def _ensure_root_logger(level: int | str | None = None) -> None:
    global _ROOT_CONFIGURED
    resolved_level = _normalize_level(level)
    if _ROOT_CONFIGURED:
        root = logging.getLogger()
        root.setLevel(resolved_level)
        for h in root.handlers:
            h.setLevel(resolved_level)
        return

    os.makedirs(LOG_DIR, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(resolved_level)

    has_file = any(isinstance(h, RotatingFileHandler) for h in root.handlers)
    has_console = any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in root.handlers
    )

    if not has_file or not has_console:
        file_handler, console_handler = _build_handlers(resolved_level)
        root.addHandler(file_handler)
        root.addHandler(console_handler)

    _ROOT_CONFIGURED = True


def setup_logger(name: str = "mirofish", level: int | str | None = None) -> logging.Logger:
    resolved_level = _normalize_level(level)
    _ensure_root_logger(resolved_level)

    logger = logging.getLogger(name)
    logger.setLevel(resolved_level)
    logger.propagate = True

    # Avoid duplicate emits from old per-logger handlers.
    if logger.handlers:
        logger.handlers.clear()

    return logger


def get_logger(name: str = "mirofish") -> logging.Logger:
    return setup_logger(name)


logger = setup_logger()


# 便捷方法
def debug(msg: str, *args, **kwargs) -> None:
    logger.debug(msg, *args, **kwargs)

def info(msg: str, *args, **kwargs) -> None:
    logger.info(msg, *args, **kwargs)

def warning(msg: str, *args, **kwargs) -> None:
    logger.warning(msg, *args, **kwargs)

def error(msg: str, *args, **kwargs) -> None:
    logger.error(msg, *args, **kwargs)

def critical(msg: str, *args, **kwargs) -> None:
    logger.critical(msg, *args, **kwargs)
