"""评价指标: 准确率、精确率、召回率、F1、AUC 及混淆矩阵。"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray],
    task: str,
) -> Dict[str, float]:
    """计算常用评价指标。

    binary 任务下额外给出正类(虚假新闻)的精确率/召回率/F1 与 AUC。
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    metrics: Dict[str, float] = {
        "acc": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }

    if task == "binary":
        p, r, f, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=[0, 1], average=None, zero_division=0
        )
        metrics.update({
            "precision_real": float(p[0]),
            "recall_real": float(r[0]),
            "f1_real": float(f[0]),
            "precision_fake": float(p[1]),
            "recall_fake": float(r[1]),
            "f1_fake": float(f[1]),
        })
        if y_prob is not None:
            try:
                metrics["auc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
            except ValueError:
                metrics["auc"] = float("nan")
    return metrics


def confusion(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))


def find_best_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    metric: str = "macro_f1",
    num: int = 91,
) -> tuple[float, float]:
    """在验证集上扫描阈值, 返回使目标指标最大的阈值与对应分数。

    metric: ``macro_f1`` (推荐, 兼顾两类) 或 ``f1_fake`` (只看虚假类)。
    """
    thresholds = np.linspace(0.05, 0.95, num)
    best_t, best_score = 0.5, -1.0
    for t in thresholds:
        pred = (probs[:, 1] >= t).astype(int)
        if metric == "f1_fake":
            score = float(f1_score(y_true, pred, pos_label=1, zero_division=0))
        else:
            score = float(f1_score(y_true, pred, average="macro", zero_division=0))
        if score > best_score:
            best_score, best_t = score, float(t)
    return best_t, best_score


def text_report(y_true: np.ndarray, y_pred: np.ndarray, target_names=None) -> str:
    return classification_report(
        y_true, y_pred, labels=list(range(len(target_names))) if target_names else None,
        target_names=target_names, digits=4, zero_division=0,
    )
