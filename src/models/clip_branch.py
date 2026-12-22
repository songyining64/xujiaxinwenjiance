"""CLIP 图文一致性分支 (使用离线预计算的 CLIP 特征)。

CLIP 冻结, 其图像/文本嵌入在 ``scripts/precompute_clip.py`` 中预先算好并缓存。
训练时本模块只做: 归一化 -> 余弦相似度 / 交互特征 -> 线性投影, 开销极小。

interaction:
- ``basic`` : [sim, mean|img-txt|, proj(img), proj(txt)]   (原始版本, 兼容旧权重)
- ``full``  : 在 basic 基础上增加完整交互向量 proj([img*txt ; |img-txt|]),
              让"图文哪些语义维度不一致"直接参与分类, 而不是压成一个标量
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CLIPConsistencyBranch(nn.Module):
    def __init__(
        self,
        feat_dim: int = 512,
        output_dim: int = 256,
        dropout: float = 0.1,
        interaction: str = "basic",
    ) -> None:
        super().__init__()
        if interaction not in ("basic", "full"):
            raise ValueError(f"未知 clip_interaction: {interaction}")
        self.interaction = interaction
        self.proj_img = nn.Linear(feat_dim, output_dim)
        self.proj_txt = nn.Linear(feat_dim, output_dim)
        self.drop = nn.Dropout(dropout)
        # basic 输出: [相似度(1), 逐元素差绝对值的均值(1), 投影图像(d), 投影文本(d)]
        self.out_dim = 2 * output_dim + 2
        if interaction == "full":
            self.proj_inter = nn.Sequential(
                nn.Linear(2 * feat_dim, output_dim),
                nn.GELU(),
                nn.LayerNorm(output_dim),
            )
            self.out_dim += output_dim

    def forward(self, clip_img_feat: torch.Tensor, clip_txt_feat: torch.Tensor) -> torch.Tensor:
        img = F.normalize(clip_img_feat, dim=-1)
        txt = F.normalize(clip_txt_feat, dim=-1)
        sim = (img * txt).sum(dim=-1, keepdim=True)                 # 余弦相似度
        diff = (img - txt).abs().mean(dim=-1, keepdim=True)         # 逐元素差异
        pi = self.drop(self.proj_img(img))
        pt = self.drop(self.proj_txt(txt))
        parts = [sim, diff, pi, pt]
        if self.interaction == "full":
            # 放大到 O(1) 量级 (单位向量逐元素值约 1/sqrt(d))
            scale = img.shape[-1] ** 0.5
            inter = torch.cat([img * txt * scale, (img - txt).abs() * scale], dim=-1)
            parts.append(self.drop(self.proj_inter(inter)))
        return torch.cat(parts, dim=-1)
