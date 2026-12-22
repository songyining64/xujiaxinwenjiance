#!/usr/bin/env python3
"""在已训练模型上做验证集阈值调优 (不重新训练)。

用途: 单独衡量"阈值调优"这一项的增益, 与 baseline (argmax) 对比。

    python scripts/tune_threshold.py \
        --ckpt outputs/mmfn_fakeddit/best_model.pt --run_name mmfn_thr
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import resolve_device, resolve_run_config
from src.data import DataConfig, build_dataloaders, label_name, make_tokenizer, num_classes
from src.engine import evaluate
from src.metrics import confusion, find_best_threshold, text_report
from src.models import MMFN
from src.plots import plot_confusion
from src.utils import get_logger, load_checkpoint, setup_hf_mirror


def parse_args():
    p = argparse.ArgumentParser(description="验证集阈值调优")
    p.add_argument("--config", default=None, help="配置文件路径(缺省时优先读取 ckpt 内嵌配置)")
    p.add_argument("--override", nargs="*", default=[])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--run_name", default="mmfn_thr")
    p.add_argument("--threshold_metric", default="macro_f1", choices=["macro_f1", "f1_fake"])
    p.add_argument("--device", default="auto")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_hf_mirror()
    logger = get_logger("tune")
    device = resolve_device(args.device)

    ckpt = load_checkpoint(args.ckpt, device)
    cfg = resolve_run_config(ckpt, args.config, args.override)

    modality = ckpt.get("modality") or "both"
    task = cfg["data"]["task"]
    n_cls = num_classes(task)
    if task != "binary":
        logger.warning("阈值调优仅对二分类有意义, 当前 task=%s", task)

    use_text = modality in ("both", "text")
    use_clip = bool(cfg["model"].get("use_clip", False) and modality == "both")
    tokenizer = make_tokenizer(cfg["model"]["text_model"]) if use_text else None
    dcfg = DataConfig.from_dict(cfg)
    loaders = build_dataloaders(dcfg, tokenizer, modality=modality, require_clip=use_clip)

    model = MMFN.from_config(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])

    _, y_val, _, prob_val, _ = evaluate(model, loaders["val"], device, task, n_cls, modality=modality)
    thr, score = find_best_threshold(y_val, prob_val, metric=args.threshold_metric)
    logger.info("验证集最优阈值 = %.2f (%s=%.4f)", thr, args.threshold_metric, score)

    base_metrics, *_ = evaluate(model, loaders["test"], device, task, n_cls, modality=modality)
    metrics, y_true, y_pred, y_prob, _ = evaluate(
        model, loaders["test"], device, task, n_cls, modality=modality, threshold=thr,
    )

    out = Path(cfg["output"]["dir"]) / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    hist_src = Path(args.ckpt).parent / "history.json"
    if hist_src.exists():
        shutil.copy(hist_src, out / "history.json")
    (out / "threshold.json").write_text(
        json.dumps({"threshold": thr, "tuned": True}, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "test_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    names = [label_name(i, task) for i in range(n_cls)]
    plot_confusion(confusion(y_true, y_pred, n_cls), names,
                   str(out / "confusion_matrix.png"), title=f"Test ({args.run_name})")
    (out / "classification_report.txt").write_text(text_report(y_true, y_pred, names), encoding="utf-8")

    logger.info("argmax  : %s", {k: round(v, 4) for k, v in base_metrics.items() if k in ("acc", "f1_macro", "f1_fake", "auc")})
    logger.info("thr=%.2f : %s", thr, {k: round(v, 4) for k, v in metrics.items() if k in ("acc", "f1_macro", "f1_fake", "auc")})
    logger.info("结果保存: %s", out)


if __name__ == "__main__":
    main()
