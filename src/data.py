"""数据管道: 读取 CSV -> 文本分词 + 图像变换 -> Dataset/DataLoader。

数据集: Fakeddit 子集 (ams-99/fakeddit_9k), 字段 text / image_path / 6_way_label。
- 6way 任务: 直接使用 0~5 六分类。
- binary 任务: 0=true 映射为 0; 1~5=fake 映射为 1。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Fakeddit 6 类标签中文释义 (用于报告展示)
FAKEDDIT_LABELS = {
    0: "真实 (true)",
    1: "讽刺/戏仿 (satire/parody)",
    2: "误导内容 (misleading content)",
    3: "虚假关联 (false connection)",
    4: "篡改内容 (manipulated content)",
    5: "冒名内容 (imposter content)",
}


def label_name(label: int, task: str) -> str:
    if task == "binary":
        return "虚假 (fake)" if label == 1 else "真实 (real)"
    return FAKEDDIT_LABELS.get(int(label), str(label))


@dataclass
class DataConfig:
    root: str
    train_csv: str
    val_csv: str
    test_csv: str
    image_dir: str
    label_col: str = "6_way_label"
    text_col: str = "text"
    image_col: str = "image_path"
    task: str = "binary"
    max_text_len: int = 64
    num_workers: int = 0
    batch_size: int = 16
    image_size: int = 224
    limit: int = 0  # >0 时仅使用前 N 条样本 (调试用)
    clip_feats_dir: str | None = None  # CLIP 预计算特征目录

    @classmethod
    def from_dict(cls, cfg: Dict) -> "DataConfig":
        d = cfg["data"]
        m = cfg["model"]
        t = cfg["train"]
        return cls(
            root=d["root"],
            train_csv=d["train_csv"],
            val_csv=d["val_csv"],
            test_csv=d["test_csv"],
            image_dir=d["image_dir"],
            label_col=d["label_col"],
            text_col=d["text_col"],
            image_col=d["image_col"],
            task=d["task"],
            max_text_len=d["max_text_len"],
            num_workers=d["num_workers"],
            batch_size=t["batch_size"],
            image_size=m["image_size"],
            limit=d.get("limit", 0),
            clip_feats_dir=d.get("clip_feats_dir"),
        )


def build_image_transform(image_size: int, train: bool) -> transforms.Compose:
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    if train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


class FakeNewsDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        image_dir: str,
        tokenizer,
        label_col: str,
        text_col: str,
        image_col: str,
        task: str,
        max_text_len: int,
        image_size: int,
        train: bool,
        limit: int = 0,
        clip_feats_path: str | None = None,
        modality: str = "both",
        require_clip: bool = False,
    ) -> None:
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        if limit and limit > 0:
            self.df = self.df.iloc[:limit].reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.tokenizer = tokenizer
        self.label_col = label_col
        self.text_col = text_col
        self.image_col = image_col
        self.task = task
        self.max_text_len = max_text_len
        self.image_size = image_size
        self.modality = modality
        self.transform = build_image_transform(image_size, train)
        self._miss_warned = False
        self.clip_feats = None
        if require_clip:
            if not clip_feats_path or not Path(clip_feats_path).exists():
                raise FileNotFoundError(
                    f"未找到 CLIP 预计算特征文件: {clip_feats_path}; "
                    "请先运行 `python3 scripts/precompute_clip.py --config configs/clip.yaml`"
                )
            data = np.load(clip_feats_path)
            self.clip_feats = (data["img_feat"], data["txt_feat"])
            if limit and limit > 0:
                self.clip_feats = (self.clip_feats[0][:limit], self.clip_feats[1][:limit])

    def __len__(self) -> int:
        return len(self.df)

    def _load_image(self, rel_path: str) -> torch.Tensor:
        name = os.path.basename(str(rel_path))
        path = self.image_dir / name
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            if not self._miss_warned:
                print(f"[warn] 图片缺失或损坏, 用灰底代替: {path}")
                self._miss_warned = True
            img = Image.new("RGB", (self.cfg_size, self.cfg_size), (128, 128, 128))
        return self.transform(img)

    @property
    def cfg_size(self) -> int:
        return self.image_size

    def _target(self, raw) -> int:
        raw = int(raw)
        if self.task == "binary":
            return 0 if raw == 0 else 1
        return raw

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        item: Dict[str, torch.Tensor] = {
            "label": torch.tensor(self._target(row[self.label_col]), dtype=torch.long),
        }
        if self.modality in ("both", "text"):
            if self.tokenizer is None:
                raise ValueError(f"modality={self.modality} 需要提供 tokenizer")
            text = str(row[self.text_col]) if pd.notna(row[self.text_col]) else ""
            enc = self.tokenizer(
                text,
                max_length=self.max_text_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            item["input_ids"] = enc["input_ids"].squeeze(0)
            item["attention_mask"] = enc["attention_mask"].squeeze(0)
        if self.modality in ("both", "image"):
            item["image"] = self._load_image(row[self.image_col])
        if self.clip_feats is not None:
            item["clip_img_feat"] = torch.as_tensor(self.clip_feats[0][idx], dtype=torch.float32)
            item["clip_txt_feat"] = torch.as_tensor(self.clip_feats[1][idx], dtype=torch.float32)
        return item


def make_tokenizer(text_model: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(text_model)


def build_dataloaders(
    cfg: DataConfig,
    tokenizer=None,
    modality: str = "both",
    require_clip: bool = False,
) -> Dict[str, DataLoader]:
    root = Path(cfg.root)
    loaders: Dict[str, DataLoader] = {}
    splits = {"train": cfg.train_csv, "val": cfg.val_csv, "test": cfg.test_csv}
    for split, csv_name in splits.items():
        clip_path = None
        if require_clip:
            clip_dir = cfg.clip_feats_dir or "data/processed"
            clip_path = str(Path(clip_dir) / f"clip_feats_{split}.npz")
        ds = FakeNewsDataset(
            csv_path=str(root / csv_name),
            image_dir=cfg.image_dir,
            tokenizer=tokenizer,
            label_col=cfg.label_col,
            text_col=cfg.text_col,
            image_col=cfg.image_col,
            task=cfg.task,
            max_text_len=cfg.max_text_len,
            image_size=cfg.image_size,
            train=(split == "train"),
            limit=cfg.limit,
            clip_feats_path=clip_path,
            modality=modality,
            require_clip=require_clip,
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=cfg.batch_size,
            shuffle=(split == "train"),
            num_workers=cfg.num_workers,
            pin_memory=False,
            drop_last=False,
        )
    return loaders


def compute_class_weights(csv_path: str, label_col: str, task: str, num_classes: int) -> torch.Tensor:
    df = pd.read_csv(csv_path)
    raw = df[label_col].astype(int)
    labels = (raw.apply(lambda x: 0 if x == 0 else 1) if task == "binary" else raw)
    counts = np.bincount(labels.to_numpy(), minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def num_classes(task: str) -> int:
    return 2 if task == "binary" else 6
