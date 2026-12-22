"""通用工具: 随机种子、日志、HF 国内镜像、目录管理。"""
from __future__ import annotations

import logging
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch


def setup_hf_mirror() -> None:
    """未显式配置时, 默认走 HuggingFace 国内镜像, 便于国内网络下载模型。"""
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_logger(name: str = "mmfn", log_file: str | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    if not logger.handlers:
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    if log_file:
        target = str(Path(log_file).resolve())
        has_file = any(
            isinstance(h, logging.FileHandler) and str(Path(h.baseFilename).resolve()) == target
            for h in logger.handlers
        )
        if not has_file:
            Path(log_file).parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setFormatter(fmt)
            logger.addHandler(fh)
    return logger


def load_checkpoint(path: str | os.PathLike, device: str) -> Dict[str, Any]:
    """安全加载权重, 兼容纯 state_dict 与自包含字典两种格式。"""
    obj = torch.load(path, map_location=device, weights_only=True)
    if isinstance(obj, dict) and "state_dict" in obj:
        return obj
    return {"state_dict": obj}


def ensure_dir(path: str | os.PathLike) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def count_parameters(model: torch.nn.Module, trainable_only: bool = True) -> int:
    ps = model.parameters()
    if trainable_only:
        ps = (p for p in ps if p.requires_grad)
    return sum(p.numel() for p in ps)
