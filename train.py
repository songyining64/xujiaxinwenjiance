#!/usr/bin/env python3
"""训练入口。

示例:
    export HF_ENDPOINT=https://hf-mirror.com
    python train.py --config configs/default.yaml \\
        --override data.task=binary train.epochs=8 model.fusion=cross_attn
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.config import load_config, resolve_device, set_overrides
from src.data import (
    DataConfig,
    build_dataloaders,
    compute_class_weights,
    label_name,
    make_tokenizer,
    num_classes,
)
from src.engine import (
    build_criterion,
    build_optimizer,
    build_scheduler,
    evaluate,
    set_text_bert_trainable,
    train_one_epoch,
)
from src.metrics import confusion, find_best_threshold, text_report
from src.models import MMFN
from src.plots import plot_confusion, plot_curves
from src.utils import ensure_dir, get_logger, set_seed, setup_hf_mirror


def parse_args():
    p = argparse.ArgumentParser(description="多模态虚假新闻检测 - 训练")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--override", nargs="*", default=[], help="覆盖配置, 如 data.task=binary")
    p.add_argument("--modality", default="both", choices=["both", "text", "image"], help="消融: 使用哪些模态")
    p.add_argument("--run_name", default=None)
    p.add_argument("--device", default="auto")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_hf_mirror()
    cfg = set_overrides(load_config(args.config), args.override)

    run_name = args.run_name or cfg["output"]["run_name"]
    if args.modality != "both":
        run_name = f"{run_name}_{args.modality}"
    out_dir = ensure_dir(Path(cfg["output"]["dir"]) / run_name)
    logger = get_logger("mmfn", str(out_dir / "train.log"))
    logger.info("输出目录: %s", out_dir)
    logger.info("配置: %s", json.dumps(cfg, ensure_ascii=False))

    set_seed(cfg.get("seed", 42))
    device = resolve_device(args.device)
    logger.info("设备: %s", device)

    task = cfg["data"]["task"]
    n_cls = num_classes(task)

    use_text = args.modality in ("both", "text")
    use_clip = bool(cfg["model"].get("use_clip", False) and args.modality == "both")
    tokenizer = make_tokenizer(cfg["model"]["text_model"]) if use_text else None
    dcfg = DataConfig.from_dict(cfg)
    loaders = build_dataloaders(dcfg, tokenizer, modality=args.modality, require_clip=use_clip)
    logger.info("样本数: train=%d val=%d test=%d", *(len(loaders[s].dataset) for s in ["train", "val", "test"]))

    class_weights = compute_class_weights(
        str(Path(cfg["data"]["root"]) / cfg["data"]["train_csv"]),
        cfg["data"]["label_col"], task, n_cls,
    )
    logger.info("类别权重: %s", class_weights.tolist())

    model = MMFN.from_config(cfg).to(device)

    # 两阶段微调: 前 N 轮冻结 BERT 主体只训头部
    freeze_epochs = int(cfg["train"].get("freeze_text_epochs", 0))
    if freeze_epochs > 0 and use_text:
        set_text_bert_trainable(model, False)
        logger.info("前 %d 轮冻结 BERT (仅训练头部), 之后解冻微调", freeze_epochs)
    text_unfrozen = not (freeze_epochs > 0 and use_text)

    criterion = build_criterion(cfg, class_weights, device)
    optimizer = build_optimizer(model, cfg, modality=args.modality)
    active_params = sum(p.numel() for g in optimizer.param_groups for p in g["params"] if p.requires_grad)
    logger.info("当前模态(%s)可训练参数量: %.2fM", args.modality, active_params / 1e6)

    steps_per_epoch = len(loaders["train"])
    total_steps = steps_per_epoch * cfg["train"]["epochs"]
    freeze_steps = freeze_epochs * steps_per_epoch if (freeze_epochs > 0 and use_text) else 0
    scheduler = build_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_ratio=cfg["train"].get("warmup_ratio", 0.1),
        freeze_text_steps=freeze_steps,
    )

    monitor = cfg["train"].get("monitor", "val_f1_macro")
    best_score = -1.0
    best_state = None
    best_threshold = None
    tune_thr = task == "binary" and bool(cfg["train"].get("tune_threshold", False))
    thr_metric = cfg["train"].get("threshold_metric", "macro_f1")
    patience = cfg["train"].get("early_stop_patience", 3)
    bad = 0
    history = []

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        if not text_unfrozen and epoch > freeze_epochs:
            set_text_bert_trainable(model, True)
            text_unfrozen = True
            logger.info("epoch %d: 解冻 BERT, 进入微调阶段", epoch)
        t0 = time.time()
        tr_metrics, tr_loss = train_one_epoch(
            model, loaders["train"], optimizer, scheduler, criterion,
            device, task, cfg["train"].get("grad_clip", 1.0), modality=args.modality,
        )
        val_metrics, _yv, _pv, val_prob, val_loss = evaluate(
            model, loaders["val"], device, task, n_cls, criterion, modality=args.modality,
        )
        thr, thr_score = None, None
        if tune_thr:
            thr, thr_score = find_best_threshold(_yv, val_prob, metric=thr_metric)
        row = {
            "epoch": epoch,
            "train_loss": tr_loss,
            "val_loss": val_loss,
            "train_acc": tr_metrics["acc"],
            "val_acc": val_metrics["acc"],
            "train_f1_macro": tr_metrics["f1_macro"],
            "val_f1_macro": val_metrics["f1_macro"],
            "lr_head": optimizer.param_groups[-1]["lr"],
            "sec": round(time.time() - t0, 1),
        }
        if thr is not None:
            row["val_threshold"] = thr
            row["val_thr_score"] = thr_score
            row["val_thr_metric"] = thr_metric
        history.append(row)
        logger.info(
            "epoch %d | train loss %.4f acc %.4f f1 %.4f | val loss %.4f acc %.4f f1 %.4f%s | %.1fs",
            epoch, tr_loss, tr_metrics["acc"], tr_metrics["f1_macro"],
            val_loss, val_metrics["acc"], val_metrics["f1_macro"],
            (f" thr %.2f {thr_metric} %.4f" % (thr, thr_score)) if thr is not None else "",
            row["sec"],
        )

        score = val_metrics.get(monitor.replace("val_", ""), val_metrics.get("f1_macro", 0.0))
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_threshold = thr if tune_thr else None
            bad = 0
            logger.info("  -> 新最优 (%s=%.4f)", monitor, score)
        else:
            bad += 1
            if bad >= patience:
                logger.info("早停于 epoch %d", epoch)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    ckpt_payload = {
        "state_dict": model.state_dict(),
        "config": cfg,
        "threshold": float(best_threshold) if best_threshold is not None else None,
        "modality": args.modality,
    }
    torch.save(ckpt_payload, out_dir / "best_model.pt")
    with open(out_dir / "threshold.json", "w", encoding="utf-8") as f:
        json.dump({"threshold": best_threshold, "tuned": tune_thr}, f, ensure_ascii=False, indent=2)
    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    plot_curves(history, str(out_dir / "curves.png"))

    logger.info("=== 测试集评估 (best model, threshold=%s) ===", best_threshold)
    test_metrics, y_true, y_pred, y_prob, _ = evaluate(
        model, loaders["test"], device, task, n_cls, None, modality=args.modality,
        threshold=best_threshold,
    )
    with open(out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, ensure_ascii=False, indent=2)

    names = [label_name(i, task) for i in range(n_cls)]
    cm = confusion(y_true, y_pred, n_cls)
    plot_confusion(cm, names, str(out_dir / "confusion_matrix.png"),
                   title=f"Test Confusion ({args.modality})")
    with open(out_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(text_report(y_true, y_pred, names))

    logger.info("测试指标: %s", json.dumps({k: round(v, 4) for k, v in test_metrics.items()}, ensure_ascii=False))
    np.savez(out_dir / "test_predictions.npz", y_true=y_true, y_pred=y_pred, y_prob=y_prob)
    # 保存最优模型在验证集上的预测, 供阈值调优 / 集成 (scripts/ensemble.py) 复用
    _, yv, pv, probv, _ = evaluate(
        model, loaders["val"], device, task, n_cls, None, modality=args.modality, threshold=best_threshold,
    )
    np.savez(out_dir / "val_predictions.npz", y_true=yv, y_pred=pv, y_prob=probv)
    logger.info("完成。结果保存在 %s", out_dir)


if __name__ == "__main__":
    main()
