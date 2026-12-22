#!/usr/bin/env python3
"""CLIP-only 消融基线: 只用冻结 CLIP 预计算特征 + 小型 MLP 分类 (不用 BERT / ResNet)。

用途: 回答"CLIP 单独能做到多少", 以证明 BERT+ResNet 与 CLIP 一致性特征是互补的。
特征 = [img ; txt ; img*txt ; |img-txt| ; cos_sim], 训练只需数十秒 (CPU 即可)。

    python3 scripts/train_clip_only.py --config configs/clip.yaml --run_name clip_only
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config, set_overrides
from src.data import compute_class_weights, label_name
from src.metrics import compute_metrics, confusion, text_report
from src.plots import plot_confusion, plot_curves
from src.utils import ensure_dir, get_logger, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="CLIP-only 基线")
    p.add_argument("--config", default="configs/clip.yaml")
    p.add_argument("--override", nargs="*", default=[])
    p.add_argument("--run_name", default="clip_only")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--patience", type=int, default=8)
    return p.parse_args()


def load_split(cfg, split: str):
    d = cfg["data"]
    feats = np.load(Path(d.get("clip_feats_dir", "data/processed")) / f"clip_feats_{split}.npz")
    img = torch.tensor(feats["img_feat"], dtype=torch.float32)
    txt = torch.tensor(feats["txt_feat"], dtype=torch.float32)
    df = pd.read_csv(Path(d["root"]) / d[f"{split}_csv"])
    raw = df[d["label_col"]].astype(int).to_numpy()
    limit = int(d.get("limit", 0) or 0)
    if limit > 0:
        img = img[:limit]
        txt = txt[:limit]
        raw = raw[:limit]
    y = (raw != 0).astype(np.int64) if d["task"] == "binary" else raw
    img, txt = F.normalize(img, dim=-1), F.normalize(txt, dim=-1)
    scale = img.shape[-1] ** 0.5
    x = torch.cat([img * scale, txt * scale, img * txt * scale, (img - txt).abs() * scale,
                   (img * txt).sum(-1, keepdim=True)], dim=-1)
    return x, torch.tensor(y)


@torch.no_grad()
def run_eval(model, x, y, criterion, task):
    model.eval()
    logits = model(x)
    probs = torch.softmax(logits, -1).numpy()
    pred = probs.argmax(-1)
    return compute_metrics(y.numpy(), pred, probs, task), float(criterion(logits, y)), pred, probs


def main() -> None:
    args = parse_args()
    cfg = set_overrides(load_config(args.config), args.override)
    set_seed(cfg.get("seed", 42))
    out_dir = ensure_dir(Path(cfg["output"]["dir"]) / args.run_name)
    logger = get_logger("clip-only", str(out_dir / "train.log"))
    task = cfg["data"]["task"]
    n_cls = 2 if task == "binary" else 6

    xs = {s: load_split(cfg, s) for s in ("train", "val", "test")}
    in_dim = xs["train"][0].shape[1]
    model = nn.Sequential(
        nn.LayerNorm(in_dim), nn.Dropout(args.dropout),
        nn.Linear(in_dim, args.hidden), nn.GELU(), nn.Dropout(args.dropout),
        nn.Linear(args.hidden, n_cls),
    )
    w = compute_class_weights(str(Path(cfg["data"]["root"]) / cfg["data"]["train_csv"]),
                              cfg["data"]["label_col"], task, n_cls)
    criterion = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    x_tr, y_tr = xs["train"]
    bs = cfg["train"]["batch_size"] * 4
    best, best_state, bad, history = -1.0, None, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(x_tr))
        losses, preds = [], np.zeros(len(x_tr), dtype=np.int64)
        for i in range(0, len(x_tr), bs):
            idx = perm[i:i + bs]
            logits = model(x_tr[idx])
            loss = criterion(logits, y_tr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item()); preds[idx.numpy()] = logits.detach().argmax(-1).numpy()
        tr = compute_metrics(y_tr.numpy(), preds, None, task)
        va, va_loss, *_ = run_eval(model, *xs["val"], criterion, task)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": va_loss,
                        "train_acc": tr["acc"], "val_acc": va["acc"],
                        "train_f1_macro": tr["f1_macro"], "val_f1_macro": va["f1_macro"]})
        if va["f1_macro"] > best:
            best, bad = va["f1_macro"], 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    logger.info("训练 %d 轮, 验证集最佳 Macro-F1=%.4f", len(history), best)

    ckpt_payload = {
        "state_dict": model.state_dict(),
        "config": cfg,
        "in_dim": int(in_dim),
        "hidden": int(args.hidden),
        "dropout": float(args.dropout),
        "n_cls": int(n_cls),
    }
    torch.save(ckpt_payload, out_dir / "best_model.pt")

    te, _, pred, probs = run_eval(model, *xs["test"], criterion, task)
    y_te = xs["test"][1].numpy()
    names = [label_name(i, task) for i in range(n_cls)]
    (out_dir / "test_metrics.json").write_text(json.dumps(te, indent=2), encoding="utf-8")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / "classification_report.txt").write_text(text_report(y_te, pred, names), encoding="utf-8")
    np.savez(out_dir / "test_predictions.npz", y_true=y_te, y_pred=pred, y_prob=probs)
    _, _, v_pred, v_probs = run_eval(model, *xs["val"], criterion, task)
    np.savez(out_dir / "val_predictions.npz", y_true=xs["val"][1].numpy(), y_pred=v_pred, y_prob=v_probs)
    plot_curves(history, str(out_dir / "curves.png"))
    plot_confusion(confusion(y_te, pred, n_cls), names, str(out_dir / "confusion_matrix.png"),
                   title="Test Confusion (CLIP-only)")
    logger.info("测试指标: %s", {k: round(v, 4) for k, v in te.items()})


if __name__ == "__main__":
    main()
