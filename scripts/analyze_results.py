#!/usr/bin/env python3
"""结果分析与可视化 (基于 outputs/*/test_predictions.npz, 无需重新训练)。

生成到 report/figures/:
- roc_compare.png        各模型 ROC 曲线对比
- clip_sim_by_label.png  测试集 CLIP 图文余弦相似度按 6 类原始标签的分布
- per_class_acc.png      各模型在 6 类原始标签上的二分类准确率
- analysis.json          上述数值, 供 make_report.py 引用

    python3 scripts/analyze_results.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

from src.data import FAKEDDIT_LABELS  # noqa: E402
from src.plots import plt  # noqa: E402  (复用中文字体设置)

OUT = ROOT / "outputs"
FIG = ROOT / "report" / "figures"

RUNS = [
    ("mmfn_text", "Text-only"),
    ("mmfn_image", "Image-only"),
    ("clip_only", "CLIP-only"),
    ("mmfn_concat", "Concat"),
    ("mmfn_fakeddit", "CrossAttn"),
    ("mmfn_clip", "CrossAttn+CLIP"),
    ("mmfn_clip_gated", "CLIP 门控"),
    ("mmfn_clip_v2", "CLIP 门控 v2"),
    ("ens_clip_gated", "后期融合集成"),
]
SHORT = {0: "0 真实", 1: "1 讽刺", 2: "2 误导", 3: "3 虚假关联", 4: "4 篡改", 5: "5 冒名"}


def load_preds(key: str):
    p = OUT / key / "test_predictions.npz"
    if not p.exists():
        return None
    d = np.load(p)
    return d["y_true"], d["y_pred"], d["y_prob"]


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "raw" / "test_balanced.csv")
    labels6 = df["6_way_label"].astype(int).to_numpy()
    analysis = {"per_class_acc": {}, "auc": {}}

    # ---- ROC 对比 ----
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for key, name in RUNS:
        r = load_preds(key)
        if r is None:
            continue
        y, pred, prob = r
        fpr, tpr, _ = roc_curve(y, prob[:, 1])
        auc = roc_auc_score(y, prob[:, 1])
        analysis["auc"][key] = float(auc)
        ax.plot(fpr, tpr, lw=1.6, label=f"{name} (AUC={auc:.3f})")
        accs = {}
        for c in sorted(set(labels6)):
            m = labels6 == c
            accs[int(c)] = float((pred[m] == y[m]).mean())
        analysis["per_class_acc"][key] = accs
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("假阳性率 (FPR)")
    ax.set_ylabel("真阳性率 (TPR)")
    ax.set_title("测试集 ROC 曲线对比 (正类 = 虚假)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "roc_compare.png", dpi=150)
    plt.close(fig)

    # ---- CLIP 相似度分布 ----
    feats = np.load(ROOT / "data" / "processed" / "clip_feats_test.npz")
    img = feats["img_feat"] / np.linalg.norm(feats["img_feat"], axis=-1, keepdims=True)
    txt = feats["txt_feat"] / np.linalg.norm(feats["txt_feat"], axis=-1, keepdims=True)
    sim = (img * txt).sum(-1)
    classes = [c for c in sorted(set(labels6)) if (labels6 == c).sum() >= 20]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.boxplot([sim[labels6 == c] for c in classes], showfliers=False)
    ax.set_xticks(range(1, len(classes) + 1))
    ax.set_xticklabels([SHORT[c] for c in classes])
    ax.set_ylabel("CLIP 图文余弦相似度")
    ax.set_title("测试集 CLIP 图文相似度按原始类别分布")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "clip_sim_by_label.png", dpi=150)
    plt.close(fig)
    analysis["clip_sim_mean"] = {int(c): float(sim[labels6 == c].mean()) for c in sorted(set(labels6))}

    # ---- 分类别准确率 ----
    keys = [k for k, _ in RUNS if k in analysis["per_class_acc"]]
    names = dict(RUNS)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    width = 0.8 / max(len(keys), 1)
    for i, k in enumerate(keys):
        vals = [analysis["per_class_acc"][k].get(int(c), np.nan) for c in classes]
        ax.bar(np.arange(len(classes)) + i * width, vals, width, label=names[k])
    ax.set_xticks(np.arange(len(classes)) + width * (len(keys) - 1) / 2)
    ax.set_xticklabels([SHORT[c] for c in classes])
    ax.set_ylim(0.3, 1.0)
    ax.set_ylabel("准确率")
    ax.set_title("各模型在原始 6 类上的二分类准确率")
    ax.legend(fontsize=7, ncol=4)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "per_class_acc.png", dpi=150)
    plt.close(fig)

    analysis["label_names"] = {int(k): v for k, v in FAKEDDIT_LABELS.items()}
    analysis["n_test_per_label"] = {int(c): int((labels6 == c).sum()) for c in sorted(set(labels6))}
    (FIG / "analysis.json").write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"分析图已生成: {FIG}")


if __name__ == "__main__":
    main()
