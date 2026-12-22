#!/usr/bin/env python3
"""评估已训练模型 (默认在测试集上)。

    python evaluate.py --config configs/default.yaml --ckpt outputs/mmfn_fakeddit/best_model.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import resolve_device, resolve_run_config
from src.data import DataConfig, build_dataloaders, label_name, make_tokenizer, num_classes
from src.engine import evaluate
from src.metrics import confusion, text_report
from src.models import MMFN
from src.plots import plot_confusion
from src.utils import get_logger, load_checkpoint, setup_hf_mirror


def parse_args():
    p = argparse.ArgumentParser(description="多模态虚假新闻检测 - 评估")
    p.add_argument("--config", default=None, help="配置文件路径(缺省时优先读取 ckpt 内嵌配置)")
    p.add_argument("--override", nargs="*", default=[])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--modality", default=None, choices=["both", "text", "image"])
    p.add_argument("--threshold", type=float, default=None, help="手动指定二分类判决阈值")
    p.add_argument("--device", default="auto")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_hf_mirror()
    device = resolve_device(args.device)
    logger = get_logger("mmfn-eval")

    ckpt = load_checkpoint(args.ckpt, device)
    cfg = resolve_run_config(ckpt, args.config, args.override)

    modality = args.modality or ckpt.get("modality") or "both"
    task = cfg["data"]["task"]
    n_cls = num_classes(task)

    use_text = modality in ("both", "text")
    use_clip = bool(cfg["model"].get("use_clip", False) and modality == "both")
    tokenizer = make_tokenizer(cfg["model"]["text_model"]) if use_text else None
    dcfg = DataConfig.from_dict(cfg)
    loaders = build_dataloaders(dcfg, tokenizer, modality=modality, require_clip=use_clip)

    model = MMFN.from_config(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])

    threshold = args.threshold
    if threshold is None and args.split == "test" and task == "binary":
        thr_path = Path(args.ckpt).parent / "threshold.json"
        if thr_path.exists():
            threshold = json.loads(thr_path.read_text(encoding="utf-8")).get("threshold")
        if threshold is None:
            threshold = ckpt.get("threshold")
        if threshold is not None:
            logger.info("使用验证集调优阈值: %s", threshold)

    metrics, y_true, y_pred, y_prob, _ = evaluate(
        model, loaders[args.split], device, task, n_cls,
        modality=modality, threshold=threshold,
    )
    names = [label_name(i, task) for i in range(n_cls)]
    logger.info("指标: %s", json.dumps({k: round(v, 4) for k, v in metrics.items()}, ensure_ascii=False))
    print(text_report(y_true, y_pred, names))

    out = Path(args.ckpt).parent / f"eval_{args.split}_{modality}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    plot_confusion(confusion(y_true, y_pred, n_cls), names,
                   str(out / "confusion_matrix.png"), title=f"{args.split} ({modality})")


if __name__ == "__main__":
    main()
