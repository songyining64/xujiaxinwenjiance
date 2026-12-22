"""训练/评估引擎。"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .metrics import compute_metrics


def _to_device(batch: Dict[str, torch.Tensor], device: str) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    task: str,
    num_classes: int,
    criterion: nn.Module | None = None,
    modality: str = "both",
    threshold: float | None = None,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray, float]:
    model.eval()
    losses: List[float] = []
    logits_all, y_all = [], []
    for batch in tqdm(loader, desc="eval", leave=False):
        batch = _to_device(batch, device)
        labels = batch.pop("label")
        logits, _ = model(**batch, modality=modality)
        if criterion is not None:
            losses.append(float(criterion(logits, labels).item()))
        logits_all.append(logits.detach().cpu())
        y_all.append(labels.detach().cpu())

    logits = torch.cat(logits_all)
    y_true = torch.cat(y_all).numpy()
    probs = torch.softmax(logits, dim=-1).numpy()
    y_pred = predict_labels(probs, task, threshold)
    metrics = compute_metrics(y_true, y_pred, probs, task)
    loss = float(np.mean(losses)) if losses else float("nan")
    return metrics, y_true, y_pred, probs, loss


def predict_labels(probs: np.ndarray, task: str, threshold: float | None = None) -> np.ndarray:
    """按阈值(二分类)或 argmax(多分类) 生成预测标签。"""
    if task == "binary" and threshold is not None:
        return (probs[:, 1] >= threshold).astype(np.int64)
    return probs.argmax(axis=-1).astype(np.int64)


def set_text_bert_trainable(model: nn.Module, trainable: bool) -> None:
    """冻结/解冻文本编码器的 BERT 主体 (微调两阶段策略)。"""
    for p in model.text_encoder.bert.parameters():
        p.requires_grad = trainable


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    criterion: nn.Module,
    device: str,
    task: str,
    grad_clip: float = 1.0,
    modality: str = "both",
) -> Tuple[Dict[str, float], float]:
    model.train()
    y_all, pred_all = [], []
    losses: List[float] = []
    for batch in tqdm(loader, desc="train", leave=False):
        batch = _to_device(batch, device)
        labels = batch.pop("label")
        optimizer.zero_grad()
        logits, _ = model(**batch, modality=modality)
        loss = criterion(logits, labels)
        loss.backward()
        if grad_clip:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        losses.append(float(loss.item()))
        y_all.append(labels.detach().cpu().numpy())
        pred_all.append(logits.detach().argmax(-1).cpu().numpy())

    y_true = np.concatenate(y_all)
    y_pred = np.concatenate(pred_all)
    metrics = compute_metrics(y_true, y_pred, None, task)
    return metrics, float(np.mean(losses))


def build_optimizer(model: nn.Module, cfg: Dict, modality: str = "both") -> torch.optim.Optimizer:
    t = cfg["train"]

    def split_params(named, lr: float, group_name: str):
        decay, ndecay = [], []
        for n, p in named:
            if p.ndim < 2 or n.endswith(".bias") or "norm" in n.lower():
                ndecay.append(p)
            else:
                decay.append(p)
        out = []
        if decay:
            out.append({"params": decay, "lr": lr, "weight_decay": t["weight_decay"], "group_name": group_name})
        if ndecay:
            out.append({"params": ndecay, "lr": lr, "weight_decay": 0.0, "group_name": group_name})
        return out

    groups = []
    if modality in ("both", "text"):
        groups += split_params(model.text_encoder.named_parameters(), t["lr_text"], "text")
    if modality in ("both", "image"):
        groups += split_params(model.image_encoder.named_parameters(), t["lr_image"], "image")

    head_modules = []
    if modality == "text":
        head_modules += list(model.text_head.named_parameters())
    elif modality == "image":
        head_modules += list(model.image_head.named_parameters())
    else:
        head_modules += (
            list(model.fusion.named_parameters())
            + list(model.fuse_head.named_parameters())
        )
        if getattr(model, "use_clip", False):
            head_modules += list(model.clip_branch.named_parameters())
            if getattr(model, "combine", "concat") == "gated":
                head_modules += list(model.gate.named_parameters())
                head_modules += list(model.proj_fused.named_parameters())
                head_modules += list(model.proj_clip.named_parameters())
    groups += split_params(head_modules, t["lr_head"], "head")
    return torch.optim.AdamW(groups)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.1,
    freeze_text_steps: int = 0,
):
    """线性 warmup + 线性衰减调度器; 支持文本编码器延迟解冻后的独立 warmup。"""
    total = max(int(total_steps), 1)
    freeze = max(int(freeze_text_steps), 0)

    def make_fn(delay: int):
        active = max(total - delay, 1)
        warmup = int(active * warmup_ratio)

        def lr_lambda(step: int) -> float:
            if step < delay:
                return 0.0
            s = step - delay
            if warmup > 0 and s < warmup:
                return float(s) / float(warmup)
            if active <= warmup:
                return 1.0
            return max(0.0, float(active - s) / float(active - warmup))

        return lr_lambda

    lambdas = [
        make_fn(freeze if g.get("group_name") == "text" and freeze < total else 0)
        for g in optimizer.param_groups
    ]
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambdas)


def build_criterion(cfg: Dict, class_weights: torch.Tensor | None, device: str) -> nn.Module:
    w = class_weights.to(device) if (cfg["train"].get("class_weight") and class_weights is not None) else None
    ls = float(cfg["train"].get("label_smoothing", 0.0))
    return nn.CrossEntropyLoss(weight=w, label_smoothing=ls)
