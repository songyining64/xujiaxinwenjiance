#!/usr/bin/env python3
"""单条样本推理: 给定文本与图片, 输出真实/虚假判定 (支持 CLIP 模型与阈值判定)。

    python predict.py --config configs/clip_gated.yaml \
        --ckpt outputs/mmfn_clip_gated/best_model.pt \
        --text "some headline" --image data/raw/images/xxxx.jpg
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.config import resolve_clip_model, resolve_device, resolve_run_config
from src.data import label_name, make_tokenizer, num_classes
from src.engine import predict_labels
from src.models import MMFN
from src.utils import load_checkpoint, setup_hf_mirror


def parse_args():
    p = argparse.ArgumentParser(description="多模态虚假新闻检测 - 推理")
    p.add_argument("--config", default=None, help="配置文件路径(缺省时优先读取 ckpt 内嵌配置)")
    p.add_argument("--override", nargs="*", default=[])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--text", default=None)
    p.add_argument("--image", default=None)
    p.add_argument("--modality", default=None, choices=["both", "text", "image"])
    p.add_argument("--threshold", type=float, default=None, help="手动指定二分类判决阈值")
    p.add_argument("--device", default="auto")
    return p.parse_args()


def _resolve_threshold(args, ckpt: dict, task: str) -> float | None:
    if task != "binary":
        return None
    if args.threshold is not None:
        return float(args.threshold)
    thr_path = Path(args.ckpt).parent / "threshold.json"
    if thr_path.exists():
        thr = json.loads(thr_path.read_text(encoding="utf-8")).get("threshold")
        if thr is not None:
            return float(thr)
    thr = ckpt.get("threshold")
    return float(thr) if thr is not None else None


@torch.no_grad()
def _extract_clip_features(cfg: dict, text: str, pil_img: Image.Image, device: str):
    from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

    clip_name = resolve_clip_model(cfg["model"].get("clip_model", "openai/clip-vit-base-patch32"))
    clip_model = CLIPModel.from_pretrained(clip_name).to(device).eval()
    clip_tok = CLIPTokenizer.from_pretrained(clip_name)
    clip_proc = CLIPImageProcessor.from_pretrained(clip_name)

    pixel_values = clip_proc(images=[pil_img], return_tensors="pt")["pixel_values"].to(device)
    text_inputs = clip_tok(
        [text], padding=True, truncation=True, max_length=77, return_tensors="pt"
    ).to(device)
    img_feat = clip_model.get_image_features(pixel_values=pixel_values)
    txt_feat = clip_model.get_text_features(
        input_ids=text_inputs["input_ids"],
        attention_mask=text_inputs["attention_mask"],
    )
    img_n = F.normalize(img_feat, dim=-1)
    txt_n = F.normalize(txt_feat, dim=-1)
    sim = float((img_n * txt_n).sum(dim=-1).item())
    return img_feat, txt_feat, sim


@torch.no_grad()
def main() -> None:
    args = parse_args()
    setup_hf_mirror()
    device = resolve_device(args.device)

    ckpt = load_checkpoint(args.ckpt, device)
    cfg = resolve_run_config(ckpt, args.config, args.override)

    modality = args.modality or ckpt.get("modality") or "both"
    task = cfg["data"]["task"]
    n_cls = num_classes(task)

    if modality in ("both", "text") and args.text is None:
        raise ValueError(f"modality={modality} 需要传入 --text")
    if modality in ("both", "image") and args.image is None:
        raise ValueError(f"modality={modality} 需要传入 --image")

    model = MMFN.from_config(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    input_ids = attention_mask = img_tensor = None
    pil_img = None
    if modality in ("both", "text"):
        tokenizer = make_tokenizer(cfg["model"]["text_model"])
        enc = tokenizer(
            args.text,
            max_length=cfg["data"]["max_text_len"],
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

    if modality in ("both", "image"):
        pil_img = Image.open(args.image).convert("RGB")
        size = cfg["model"]["image_size"]
        tf = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        img_tensor = tf(pil_img).unsqueeze(0).to(device)

    clip_img_feat = clip_txt_feat = None
    clip_sim = None
    if cfg["model"].get("use_clip", False) and modality == "both":
        clip_img_feat, clip_txt_feat, clip_sim = _extract_clip_features(
            cfg, args.text, pil_img, device
        )

    logits, _ = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        image=img_tensor,
        clip_img_feat=clip_img_feat,
        clip_txt_feat=clip_txt_feat,
        modality=modality,
    )
    prob = torch.softmax(logits, dim=-1)[0].cpu()
    threshold = _resolve_threshold(args, ckpt, task)
    pred = int(predict_labels(prob.unsqueeze(0).numpy(), task, threshold=threshold)[0])

    thr_note = f", 阈值={threshold:.2f}" if threshold is not None else ""
    print(f"预测: {label_name(pred, task)}  (置信度 {prob[pred]:.4f}{thr_note})")
    if clip_sim is not None:
        print(f"CLIP 图文余弦相似度: {clip_sim:.4f}")
    for i in range(n_cls):
        print(f"  {label_name(i, task):32s} {prob[i]:.4f}")


if __name__ == "__main__":
    main()
