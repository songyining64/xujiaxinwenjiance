"""配置加载工具: 读取 YAML 配置并支持命令行覆盖。

用法::

    cfg = load_config("configs/default.yaml")
    cfg["train"]["lr_text"] = 1e-5
    set_overrides(cfg, ["train.epochs=3", "model.text_model=distilbert-base-uncased"])
"""
from __future__ import annotations

import os
from typing import Any, Dict, List

import yaml


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        raise ValueError(f"配置文件为空: {path}")
    return cfg


def _set_by_path(cfg: Dict[str, Any], dotted: str, value: str) -> None:
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    raw = node.get(keys[-1], value)
    node[keys[-1]] = _coerce(value, raw)


def _coerce(value: str, like: Any) -> Any:
    """按原有值的类型自动转换命令行字符串。"""
    if isinstance(like, bool):
        return str(value).lower() in {"1", "true", "yes", "y"}
    if isinstance(like, int) and not isinstance(like, bool):
        return int(value)
    if isinstance(like, float):
        return float(value)
    # 尝试数字/布尔
    low = str(value).lower()
    if low in {"true", "false"}:
        return low == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


def set_overrides(cfg: Dict[str, Any], pairs: List[str]) -> Dict[str, Any]:
    for item in pairs or []:
        if "=" not in item:
            raise ValueError(f"覆盖参数格式应为 key=value, 收到: {item}")
        k, v = item.split("=", 1)
        _set_by_path(cfg, k.strip(), v.strip())
    return cfg


def resolve_run_config(
    ckpt: Dict[str, Any],
    config_path: str | None,
    overrides: List[str] | None = None,
    default_path: str = "configs/default.yaml",
) -> Dict[str, Any]:
    """确定推理/评估所用配置: 显式 --config > ckpt 内嵌配置 > 默认配置。

    旧版 checkpoint (只有 state_dict, 无内嵌配置) 是在跨模态注意力未使用
    padding mask 时训练的; 为保证复现其原始指标, 默认关闭 use_padding_mask。
    """
    import copy

    if config_path:
        cfg = load_config(config_path)
    elif "config" in ckpt:
        cfg = copy.deepcopy(ckpt["config"])
    else:
        cfg = load_config(default_path)
    if "config" not in ckpt:
        cfg.setdefault("model", {}).setdefault("use_padding_mask", False)
    return set_overrides(cfg, overrides or [])


def resolve_clip_model(name: str) -> str:
    """解析 CLIP 模型路径: 显式本地路径 > 仓库根目录 models/<name> > HF 仓库名。"""
    from pathlib import Path

    if Path(name).exists():
        return name
    local = Path("models") / Path(name).name
    if local.exists():
        return str(local)
    return name


def resolve_device(prefer: str | None = None) -> str:
    """选择 MPS/CPU 设备, 可用环境变量 MMFN_DEVICE 强制指定。"""
    import torch

    env = os.environ.get("MMFN_DEVICE", "").strip()
    if prefer and prefer != "auto":
        return prefer
    if env:
        return env
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
