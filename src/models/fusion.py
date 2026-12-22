"""多模态融合模块。

- ``concat``     : 直接拼接文本/图像全局表示 (强基线)
- ``cross_attn`` : 双向跨模态注意力 (文本<->图像互相查询), 再与全局表示融合
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class ConcatFusion(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(2 * dim)
        self.drop = nn.Dropout(dropout)
        self.out_dim = 2 * dim

    def forward(
        self,
        text_seq,
        text_pool,
        image_seq,
        image_pool,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = torch.cat([text_pool, image_pool], dim=-1)
        return self.drop(self.norm(x))


class CrossAttentionFusion(nn.Module):
    """双向跨模态注意力融合。

    文本序列作为 Query 去查询图像序列, 反之亦然, 得到互相增强的上下文表示,
    再与各自的全局表示拼接。
    """

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.3) -> None:
        super().__init__()
        self.t2i = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.i2t = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_t = nn.LayerNorm(dim)
        self.norm_i = nn.LayerNorm(dim)
        self.fuse = nn.Sequential(
            nn.Linear(4 * dim, 2 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(2 * dim),
        )
        self.out_dim = 2 * dim

    def forward(
        self,
        text_seq,
        text_pool,
        image_seq,
        image_pool,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        key_padding_mask = None
        valid = None
        if attention_mask is not None:
            valid = attention_mask.bool()
            # 防御全 0 mask 导致 MultiheadAttention softmax 产生 NaN
            empty_rows = ~valid.any(dim=1)
            if empty_rows.any():
                valid = valid.clone()
                valid[empty_rows, 0] = True
            key_padding_mask = ~valid

        t_ctx, _ = self.t2i(text_seq, image_seq, image_seq)   # 文本查询图像
        i_ctx, _ = self.i2t(image_seq, text_seq, text_seq, key_padding_mask=key_padding_mask)  # 图像查询文本
        if valid is not None:
            mask_f = valid.unsqueeze(-1).to(t_ctx.dtype)
            t_mean = (t_ctx * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        else:
            t_mean = t_ctx.mean(dim=1)
        t_ctx = self.norm_t(text_pool + t_mean)
        i_ctx = self.norm_i(image_pool + i_ctx.mean(dim=1))
        return self.fuse(torch.cat([text_pool, t_ctx, image_pool, i_ctx], dim=-1))


def build_fusion(name: str, dim: int, num_heads: int, dropout: float) -> nn.Module:
    name = name.lower()
    if name == "concat":
        return ConcatFusion(dim, dropout)
    if name in {"cross_attn", "cross", "attention"}:
        return CrossAttentionFusion(dim, num_heads, dropout)
    raise ValueError(f"未知融合方式: {name}")
