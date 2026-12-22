"""绘图工具: 训练曲线、混淆矩阵。"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 尽量使用系统中文/通用字体, 避免中文乱码
plt.rcParams["font.sans-serif"] = [
    "PingFang SC", "Heiti TC", "Songti SC", "Arial Unicode MS",
    "Noto Sans CJK SC", "SimHei", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


def plot_curves(history: List[Dict[str, float]], out_path: str) -> None:
    if not history:
        return
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], "-o", label="train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], "-o", label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [h["train_acc"] for h in history], "-o", label="train acc")
    axes[1].plot(epochs, [h["val_acc"] for h in history], "-o", label="val acc")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, [h["train_f1_macro"] for h in history], "-o", label="train macro-F1")
    axes[2].plot(epochs, [h["val_f1_macro"] for h in history], "-o", label="val macro-F1")
    axes[2].set_title("Macro F1")
    axes[2].set_xlabel("epoch")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion(cm: np.ndarray, labels: List[str], out_path: str, title: str = "Confusion Matrix") -> None:
    fig, ax = plt.subplots(figsize=(1.6 * len(labels) + 3, 1.6 * len(labels) + 2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
