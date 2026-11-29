"""Registro em tela e em `log.txt`."""

from __future__ import annotations

import logging
import sys
from pathlib import Path


def get_logger(name: str = "quantcam", log_file: Path | None = None) -> logging.Logger:
    """Devolve um logger que escreve na tela e, se indicado, em `log_file` (modo de anexação)."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in logger.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        target = str(log_file.resolve())
        if not any(isinstance(h, logging.FileHandler) and h.baseFilename == target for h in logger.handlers):
            fh = logging.FileHandler(target, encoding="utf-8")
            fh.setFormatter(fmt)
            logger.addHandler(fh)
    return logger
