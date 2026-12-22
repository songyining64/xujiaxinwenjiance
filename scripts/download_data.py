#!/usr/bin/env python3
"""下载并准备 Fakeddit 子集 (ams-99/fakeddit_9k)。

国内网络会自动使用 HuggingFace 镜像 hf-mirror.com。

    python scripts/download_data.py
"""
from __future__ import annotations

import os
import shutil
import sys
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

REPO = "ams-99/fakeddit_9k"
BASE = "https://hf-mirror.com/datasets/{repo}/resolve/main/{name}"
FILES = ["train_balanced.csv", "val_balanced.csv", "test_balanced.csv", "image_cache.zip"]

ROOT = Path(__file__).resolve().parents[1] / "data" / "raw"


def download(name: str) -> Path:
    url = BASE.format(repo=REPO, name=name)
    dst = ROOT / name
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[skip] {name} 已存在 ({dst.stat().st_size/1e6:.1f} MB)")
        return dst
    print(f"[downloading] {url}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dst, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=name) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    return dst


def extract_images(zip_path: Path, image_dir: Path) -> None:
    if image_dir.exists() and any(image_dir.iterdir()):
        n = sum(1 for _ in image_dir.iterdir())
        print(f"[skip] 图片目录已有 {n} 个文件: {image_dir}")
        return
    image_dir.mkdir(parents=True, exist_ok=True)
    print(f"[extract] {zip_path} -> {image_dir}")
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if m.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
        for m in tqdm(members, desc="extract"):
            with zf.open(m) as src, open(image_dir / os.path.basename(m), "wb") as dst:
                shutil.copyfileobj(src, dst)
    print(f"[done] 解压 {len(members)} 张图片")


def main() -> None:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    ROOT.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        download(name)
    extract_images(ROOT / "image_cache.zip", ROOT / "images")
    print("\n数据准备完成:")
    print(f"  CSV : {ROOT}")
    print(f"  图片: {ROOT / 'images'}")


if __name__ == "__main__":
    try:
        import requests  # noqa: F401
    except ImportError:
        sys.exit("缺少 requests, 请先 pip install requests")
    main()
