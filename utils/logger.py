import logging
import os
import sys
from utils.config import LOG_DIR


def get_logger(name: str) -> logging.Logger:
    os.makedirs(LOG_DIR, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    if not logger.handlers:
        # File handler — UTF-8 encoded
        fh = logging.FileHandler(
            os.path.join(LOG_DIR, f"{name}.log"),
            encoding="utf-8"
        )

        # Stream handler — UTF-8 for Windows console
        ch = logging.StreamHandler(
            stream=open(sys.stdout.fileno(),
                        mode="w",
                        encoding="utf-8",
                        buffering=1)
        )

        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        fh.setFormatter(fmt)
        ch.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(ch)

    return logger