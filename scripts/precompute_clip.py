#!/usr/bin/env python3
"""预计算 CLIP 图像/文本特征 (CLIP 冻结, 只需算一次)。

结果保存到 ``data/processed/clip_feats_{split}.npz``, 训练时直接读取, 避免每轮重跑 CLIP。

    python scripts/precompute_clip.py --config configs/clip.yaml
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config, resolve_clip_model, resolve_device
from src.utils import get_logger, setup_hf_mirror


def parse_args():
    p = argparse.ArgumentParser(description="预计算 CLIP 特征")
    p.add_argument("--config", default="configs/clip.yaml")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--device", default="auto")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_hf_mirror()
    cfg = load_config(args.config)
    device = resolve_device(args.device)
    logger = get_logger("precompute-clip")

    from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

    clip_model = resolve_clip_model(cfg["model"].get("clip_model", "openai/clip-vit-base-patch32"))
    logger.info("加载 CLIP: %s (device=%s)", clip_model, device)
    model = CLIPModel.from_pretrained(clip_model).to(device).eval()
    tokenizer = CLIPTokenizer.from_pretrained(clip_model)
    processor = CLIPImageProcessor.from_pretrained(clip_model)

    root = Path(cfg["data"]["root"])
    image_dir = Path(cfg["data"]["image_dir"])
    out_dir = Path(cfg["data"].get("clip_feats_dir", "data/processed"))
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {"train": cfg["data"]["train_csv"], "val": cfg["data"]["val_csv"], "test": cfg["data"]["test_csv"]}

    for split, csv_name in splits.items():
        df = pd.read_csv(root / csv_name).reset_index(drop=True)
        img_feats, txt_feats = [], []
        for i in tqdm(range(0, len(df), args.batch_size), desc=split):
            chunk = df.iloc[i:i + args.batch_size]
            texts = [str(t) if pd.notna(t) else "" for t in chunk[cfg["data"]["text_col"]]]
            pix = []
            for rel in chunk[cfg["data"]["image_col"]]:
                path = image_dir / os.path.basename(str(rel))
                try:
                    img = Image.open(path).convert("RGB")
                except Exception:
                    img = Image.new("RGB", (224, 224), (128, 128, 128))
                pix.append(np.array(img))
            pixel_values = processor(images=pix, return_tensors="pt")["pixel_values"].to(device)
            text_inputs = tokenizer(
                texts, padding=True, truncation=True, max_length=77, return_tensors="pt"
            ).to(device)
            with torch.no_grad():
                img_f = model.get_image_features(pixel_values=pixel_values)
                txt_f = model.get_text_features(
                    input_ids=text_inputs["input_ids"],
                    attention_mask=text_inputs["attention_mask"],
                )
            img_feats.append(img_f.float().cpu().numpy())
            txt_feats.append(txt_f.float().cpu().numpy())
        img_feats = np.concatenate(img_feats, axis=0)
        txt_feats = np.concatenate(txt_feats, axis=0)
        dst = out_dir / f"clip_feats_{split}.npz"
        np.savez(dst, img_feat=img_feats, txt_feat=txt_feats)
        logger.info("%s: %s  img%s txt%s", split, dst, img_feats.shape, txt_feats.shape)

    logger.info("CLIP 特征预计算完成 -> %s", out_dir)


if __name__ == "__main__":
    main()
