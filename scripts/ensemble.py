#!/usr/bin/env python3
"""后期融合 (late fusion) 集成: 加权平均两个模型的预测概率。

权重 w 与判决阈值只在**验证集**上搜索, 再一次性应用到测试集, 不接触测试标签。

    python3 scripts/ensemble.py --runs clip_only mmfn_clip_gated --run_name ens_clip_gated

需要各 run 目录下存在 val_predictions.npz / test_predictions.npz;
MMFN 模型若缺少 val_predictions.npz, 会自动加载 best_model.pt 在验证/测试集上推理并缓存。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import label_name  # noqa: E402
from src.metrics import compute_metrics, confusion, find_best_threshold, text_report  # noqa: E402
from src.plots import plot_confusion  # noqa: E402

OUT = ROOT / "outputs"


def parse_args():
    p = argparse.ArgumentParser(description="两模型后期融合")
    p.add_argument("--runs", nargs=2, required=True, help="两个 outputs/ 下的 run 名称")
    p.add_argument("--run_name", default=None)
    p.add_argument("--config", nargs=2, default=None, help="可选: 两个 run 对应的配置文件 (旧权重需要)")
    p.add_argument("--out_dir", default="outputs", help="run 所在及输出根目录 (默认 outputs)")
    p.add_argument("--device", default="auto")
    return p.parse_args()


def cached_predictions(run: str, config: str | None, device: str, out_root: Path = OUT):
    d = out_root / run
    if (d / "val_predictions.npz").exists() and (d / "test_predictions.npz").exists():
        v, t = np.load(d / "val_predictions.npz"), np.load(d / "test_predictions.npz")
        return (v["y_true"], v["y_prob"]), (t["y_true"], t["y_prob"])

    from src.config import resolve_device, resolve_run_config
    from src.data import DataConfig, build_dataloaders, make_tokenizer, num_classes
    from src.engine import evaluate
    from src.models import MMFN
    from src.utils import load_checkpoint

    dev = resolve_device(device)
    ckpt = load_checkpoint(d / "best_model.pt", dev)
    cfg = resolve_run_config(ckpt, config)
    modality = ckpt.get("modality") or "both"
    use_clip = bool(cfg["model"].get("use_clip", False) and modality == "both")
    tok = make_tokenizer(cfg["model"]["text_model"]) if modality in ("both", "text") else None
    loaders = build_dataloaders(DataConfig.from_dict(cfg), tok, modality=modality, require_clip=use_clip)
    model = MMFN.from_config(cfg).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    task, n_cls = cfg["data"]["task"], num_classes(cfg["data"]["task"])
    _, yv, pv, probv, _ = evaluate(model, loaders["val"], dev, task, n_cls, modality=modality)
    np.savez(d / "val_predictions.npz", y_true=yv, y_pred=pv, y_prob=probv)
    t = np.load(d / "test_predictions.npz")
    return (yv, probv), (t["y_true"], t["y_prob"])


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_dir)
    cfgs = args.config or [None, None]
    (yv_a, pv_a), (yt_a, pt_a) = cached_predictions(args.runs[0], cfgs[0], args.device, out_root=out_root)
    (yv_b, pv_b), (yt_b, pt_b) = cached_predictions(args.runs[1], cfgs[1], args.device, out_root=out_root)
    assert (yv_a == yv_b).all() and (yt_a == yt_b).all(), "两个 run 的样本顺序不一致"

    # 在验证集上联合搜索融合权重 w 与阈值
    best = (-1.0, 0.5, 0.5)
    for w in np.linspace(0, 1, 21):
        thr, score = find_best_threshold(yv_a, w * pv_a + (1 - w) * pv_b, metric="macro_f1")
        if score > best[0]:
            best = (score, float(w), float(thr))
    val_score, w, thr = best

    prob = w * pt_a + (1 - w) * pt_b
    pred = (prob[:, 1] >= thr).astype(np.int64)
    metrics = compute_metrics(yt_a, pred, prob, "binary")

    run_name = args.run_name or f"ens_{args.runs[0]}__{args.runs[1]}"
    out = out_root / run_name
    out.mkdir(parents=True, exist_ok=True)
    info = {"runs": args.runs, "weight_first": w, "threshold": thr, "val_macro_f1": val_score}
    (out / "ensemble.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    np.savez(out / "test_predictions.npz", y_true=yt_a, y_pred=pred, y_prob=prob)
    names = [label_name(i, "binary") for i in range(2)]
    (out / "classification_report.txt").write_text(text_report(yt_a, pred, names), encoding="utf-8")
    plot_confusion(confusion(yt_a, pred, 2), names, str(out / "confusion_matrix.png"),
                   title=f"Test Confusion ({run_name})")
    print(json.dumps(info, ensure_ascii=False))
    print({k: round(v, 4) for k, v in metrics.items()})


if __name__ == "__main__":
    main()
