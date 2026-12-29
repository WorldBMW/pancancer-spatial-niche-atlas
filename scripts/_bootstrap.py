"""所有脚本共用的引导：把 src/ 加入 sys.path，并统一日志目录。"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pancancer_niche.config import Config  # noqa: E402
from pancancer_niche.logging_utils import setup_logger  # noqa: E402


def bootstrap(name: str):
    """返回 (config, logger)。"""
    config = Config.load()
    logger = setup_logger(name, log_dir=config.log_dir())
    return config, logger
