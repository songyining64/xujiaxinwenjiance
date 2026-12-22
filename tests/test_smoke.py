"""项目核心模块冒烟测试 (不依赖网络下载预训练权重)。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

from src.config import load_config, resolve_clip_model, resolve_run_config
from src.data import DataConfig, FakeNewsDataset
from src.engine import build_optimizer, build_scheduler
from src.models import MMFN, CrossAttentionFusion
from src.utils import load_checkpoint


class _StubTextEncoder(nn.Module):
    def __init__(self, hidden_dim: int = 32) -> None:
        super().__init__()
        self.bert = nn.Embedding(128, hidden_dim)
        self.proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        seq = self.proj(self.bert(input_ids))
        return seq, seq[:, 0]


class _StubImageEncoder(nn.Module):
    def __init__(self, hidden_dim: int = 32) -> None:
        super().__init__()
        self.backbone = nn.Conv2d(3, hidden_dim, kernel_size=3, stride=2, padding=1)
        self.proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor):
        feat = self.backbone(x)
        seq = self.proj(feat.flatten(2).transpose(1, 2))
        return seq, seq.mean(dim=1)


def _make_stub_mmfn(
    fusion: str = "cross_attn",
    use_clip: bool = False,
    combine: str = "concat",
    hidden_dim: int = 32,
    clip_interaction: str = "basic",
    use_padding_mask: bool = True,
) -> MMFN:
    """构造无外部权重依赖的轻量 MMFN 实例。"""
    model = MMFN.__new__(MMFN)
    nn.Module.__init__(model)
    model.text_encoder = _StubTextEncoder(hidden_dim)
    model.image_encoder = _StubImageEncoder(hidden_dim)
    from src.models.fusion import build_fusion

    model.fusion = build_fusion(fusion, hidden_dim, num_heads=4, dropout=0.1)
    model.hidden_dim = hidden_dim
    model.use_clip = use_clip
    model.combine = combine
    model.use_padding_mask = use_padding_mask

    if use_clip:
        from src.models.clip_branch import CLIPConsistencyBranch

        model.clip_branch = CLIPConsistencyBranch(
            16, hidden_dim, dropout=0.1, interaction=clip_interaction
        )
        if combine == "gated":
            model.gate = nn.Sequential(
                nn.Linear(model.fusion.out_dim + model.clip_branch.out_dim, hidden_dim),
                nn.Sigmoid(),
            )
            model.proj_fused = nn.Linear(model.fusion.out_dim, hidden_dim)
            model.proj_clip = nn.Linear(model.clip_branch.out_dim, hidden_dim)
            fuse_in = hidden_dim
        else:
            fuse_in = model.fusion.out_dim + model.clip_branch.out_dim
    else:
        fuse_in = model.fusion.out_dim

    model.text_head = nn.Linear(hidden_dim, 2)
    model.image_head = nn.Linear(hidden_dim, 2)
    model.fuse_head = nn.Sequential(nn.Dropout(0.1), nn.Linear(fuse_in, 2))
    model.num_classes = 2
    return model


class SmokeTests(unittest.TestCase):
    def test_cross_attention_padding_mask_invariance(self) -> None:
        torch.manual_seed(0)
        fusion = CrossAttentionFusion(dim=16, num_heads=4, dropout=0.0).eval()
        text_seq_a = torch.randn(2, 12, 16)
        text_seq_b = text_seq_a.clone()
        # 修改 padding 位置的值, 开启 mask 后输出应完全一致
        text_seq_b[:, 4:, :] = torch.randn(2, 8, 16) * 100.0
        text_pool = text_seq_a[:, 0]
        image_seq = torch.randn(2, 9, 16)
        image_pool = image_seq.mean(dim=1)
        mask = torch.zeros(2, 12, dtype=torch.long)
        mask[:, :4] = 1

        out_a = fusion(text_seq_a, text_pool, image_seq, image_pool, attention_mask=mask)
        out_b = fusion(text_seq_b, text_pool, image_seq, image_pool, attention_mask=mask)
        self.assertTrue(torch.allclose(out_a, out_b, atol=1e-5))

        # 全 0 mask 边界也不应产生 NaN/Inf
        zero_mask = torch.zeros(2, 12, dtype=torch.long)
        out_zero = fusion(text_seq_a, text_pool, image_seq, image_pool, attention_mask=zero_mask)
        self.assertTrue(torch.isfinite(out_zero).all().item())

        # 无 mask 向后兼容
        out_nomask = fusion(text_seq_a, text_pool, image_seq, image_pool)
        self.assertEqual(out_nomask.shape, (2, 32))

    def test_mmfn_all_combinations_forward_backward(self) -> None:
        B, L, H = 3, 10, 16
        input_ids = torch.randint(0, 100, (B, L))
        mask = torch.ones(B, L, dtype=torch.long)
        mask[:, 5:] = 0
        image = torch.randn(B, 3, H, H)
        clip_img = torch.randn(B, 16)
        clip_txt = torch.randn(B, 16)

        for fusion in ("concat", "cross_attn"):
            for use_clip, combine, clip_inter in (
                (False, "concat", "basic"),
                (True, "concat", "basic"),
                (True, "gated", "basic"),
                (True, "gated", "full"),
            ):
                model = _make_stub_mmfn(
                    fusion=fusion,
                    use_clip=use_clip,
                    combine=combine,
                    hidden_dim=32,
                    clip_interaction=clip_inter,
                )
                logits, feat = model(
                    input_ids=input_ids,
                    attention_mask=mask,
                    image=image,
                    clip_img_feat=clip_img if use_clip else None,
                    clip_txt_feat=clip_txt if use_clip else None,
                    modality="both",
                    return_feat=True,
                )
                self.assertEqual(logits.shape, (B, 2))
                self.assertIsNotNone(feat)
                logits.sum().backward()

        # 单模态仅传入各自所需张量
        model = _make_stub_mmfn(use_clip=True, combine="gated")
        logits_t, _ = model(input_ids=input_ids, attention_mask=mask, modality="text")
        logits_i, _ = model(image=image, modality="image")
        self.assertEqual(logits_t.shape, (B, 2))
        self.assertEqual(logits_i.shape, (B, 2))

        # use_clip=True 且缺 CLIP 特征时必须明确报错
        with self.assertRaises(ValueError):
            model(input_ids=input_ids, attention_mask=mask, image=image, modality="both")

    def test_optimizer_and_scheduler_freeze_warmup(self) -> None:
        cfg = load_config("configs/optimized.yaml")
        model = _make_stub_mmfn(use_clip=True, combine="gated")

        opt_text = build_optimizer(model, cfg, modality="text")
        text_group_names = {g["group_name"] for g in opt_text.param_groups}
        self.assertEqual(text_group_names, {"text", "head"})

        opt_both = build_optimizer(model, cfg, modality="both")
        both_group_names = {g["group_name"] for g in opt_both.param_groups}
        self.assertEqual(both_group_names, {"text", "image", "head"})
        # 确认 bias 与 norm 参数 weight_decay 为 0
        for g in opt_both.param_groups:
            if g["weight_decay"] > 0:
                for p in g["params"]:
                    self.assertGreaterEqual(p.ndim, 2)

        sched = build_scheduler(opt_both, total_steps=20, warmup_ratio=0.2, freeze_text_steps=5)
        text_lrs = []
        head_lrs = []
        for _ in range(20):
            text_lrs.append(next(g["lr"] for g in opt_both.param_groups if g["group_name"] == "text"))
            head_lrs.append(next(g["lr"] for g in opt_both.param_groups if g["group_name"] == "head"))
            opt_both.step()
            sched.step()

        # 前 5 步 text lr 应为 0, 第 6 步开始线性 warmup 上升
        self.assertTrue(all(lr == 0.0 for lr in text_lrs[:5]))
        self.assertGreater(text_lrs[7], text_lrs[6])
        self.assertGreater(head_lrs[2], head_lrs[1])

    def test_load_checkpoint_compat_and_dataconfig(self) -> None:
        cfg = load_config("configs/clip_gated.yaml")
        dcfg = DataConfig.from_dict(cfg)
        self.assertEqual(dcfg.clip_feats_dir, "data/processed")
        self.assertEqual(dcfg.batch_size, cfg["train"]["batch_size"])

        model = _make_stub_mmfn()
        with tempfile.TemporaryDirectory() as tmp:
            p_raw = Path(tmp) / "raw.pt"
            p_dict = Path(tmp) / "dict.pt"
            torch.save(model.state_dict(), p_raw)
            torch.save(
                {"state_dict": model.state_dict(), "config": cfg, "threshold": 0.45, "modality": "both"},
                p_dict,
            )
            c1 = load_checkpoint(p_raw, "cpu")
            c2 = load_checkpoint(p_dict, "cpu")
            self.assertIn("state_dict", c1)
            self.assertNotIn("config", c1)
            self.assertEqual(c2["threshold"], 0.45)
            self.assertEqual(c2["modality"], "both")

            # 旧纯 state_dict 默认关闭 use_padding_mask, 新字典保留配置, overrides 优先
            r_legacy = resolve_run_config(c1, "configs/clip_gated.yaml")
            self.assertFalse(r_legacy["model"]["use_padding_mask"])
            r_legacy_ov = resolve_run_config(
                c1, "configs/clip_gated.yaml", ["model.use_padding_mask=true"]
            )
            self.assertTrue(r_legacy_ov["model"]["use_padding_mask"])
            c2_v2 = {"state_dict": c2["state_dict"], "config": load_config("configs/clip_v2.yaml")}
            r_new = resolve_run_config(c2_v2, None)
            self.assertTrue(r_new["model"]["use_padding_mask"])
            self.assertEqual(r_new["model"]["clip_interaction"], "full")
            r_new_ov = resolve_run_config(c2_v2, None, ["model.dropout=0.5"])
            self.assertEqual(r_new_ov["model"]["dropout"], 0.5)

    def test_dataset_modality_and_missing_clip_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_dir = tmp_path / "images"
            img_dir.mkdir()
            Image.new("RGB", (32, 32), (200, 100, 50)).save(img_dir / "a.jpg")
            csv_path = tmp_path / "sample.csv"
            pd.DataFrame([{"text": "hello world", "image_path": "a.jpg", "6_way_label": 0}]).to_csv(
                csv_path, index=False
            )

            # modality="image" 不需要 tokenizer
            ds_img = FakeNewsDataset(
                csv_path=str(csv_path),
                image_dir=str(img_dir),
                tokenizer=None,
                label_col="6_way_label",
                text_col="text",
                image_col="image_path",
                task="binary",
                max_text_len=16,
                image_size=32,
                train=False,
                modality="image",
            )
            item = ds_img[0]
            self.assertIn("image", item)
            self.assertNotIn("input_ids", item)
            self.assertEqual(int(item["label"]), 0)

            # require_clip=True 但特征文件缺失时应抛出 FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                FakeNewsDataset(
                    csv_path=str(csv_path),
                    image_dir=str(img_dir),
                    tokenizer=None,
                    label_col="6_way_label",
                    text_col="text",
                    image_col="image_path",
                    task="binary",
                    max_text_len=16,
                    image_size=32,
                    train=False,
                    clip_feats_path=str(tmp_path / "nonexistent.npz"),
                    modality="image",
                    require_clip=True,
                )

    def test_resolve_clip_model(self) -> None:
        import os

        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            try:
                os.chdir(tmp)
                # 无本地目录时回退原 HF 名称
                self.assertEqual(
                    resolve_clip_model("openai/clip-vit-base-patch32"),
                    "openai/clip-vit-base-patch32",
                )
                # 仓库根目录 models/<name> 存在时自动复用
                local_dir = Path("models") / "clip-vit-base-patch32"
                local_dir.mkdir(parents=True)
                self.assertEqual(
                    resolve_clip_model("openai/clip-vit-base-patch32"),
                    str(local_dir),
                )
                # 显式存在的本地路径直接返回
                explicit = Path("custom_clip")
                explicit.mkdir()
                self.assertEqual(resolve_clip_model(str(explicit)), str(explicit))
            finally:
                os.chdir(cwd)

    def test_summarize_multiseed(self) -> None:
        import json

        from scripts.summarize_multiseed import format_markdown, plot_multiseed, summarize

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seeds = [42, 123, 2024]
            offsets = {42: 0.0, 123: 0.01, 2024: -0.01}
            base = {
                "baseline": 0.77,
                "clip_gated": 0.80,
                "clip_only": 0.82,
                "ens_clip_gated": 0.83,
            }
            for prefix, f1_0 in base.items():
                for s in seeds:
                    d = root / f"{prefix}_s{s}"
                    d.mkdir(parents=True)
                    f1 = f1_0 + offsets[s]
                    metrics = {
                        "acc": f1 + 0.05,
                        "precision_fake": 0.90,
                        "recall_fake": 0.90,
                        "f1_fake": 0.90,
                        "f1_macro": f1,
                        "f1_real": 0.70,
                        "auc": f1 + 0.10,
                    }
                    (d / "test_metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

            summary = summarize(root, seeds)
            self.assertEqual(summary["models"]["clip_gated"]["n_seeds"], 3)
            self.assertAlmostEqual(summary["models"]["clip_gated"]["metrics"]["f1_macro"]["mean"], 0.80, places=6)
            self.assertAlmostEqual(summary["models"]["clip_gated"]["metrics"]["f1_macro"]["std"], 0.01, places=6)

            pair = next(p for p in summary["pairs"] if p["a"] == "clip_gated" and p["b"] == "baseline")
            self.assertEqual(pair["n_seeds"], 3)
            self.assertAlmostEqual(pair["diffs"]["f1_macro"]["mean"], 0.03, places=6)
            self.assertAlmostEqual(pair["diffs"]["f1_macro"]["std"], 0.0, places=6)

            md = format_markdown(summary)
            self.assertIn("0.8000 ± 0.0100", md)

            fig_path = root / "multiseed_compare.png"
            plot_multiseed(summary, fig_path)
            self.assertTrue(fig_path.exists() and fig_path.stat().st_size > 0)


if __name__ == "__main__":
    unittest.main()
