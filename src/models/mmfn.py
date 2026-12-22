"""完整的多模态虚假新闻检测模型 (MMFN)。"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .clip_branch import CLIPConsistencyBranch
from .encoders import ImageEncoder, TextEncoder
from .fusion import build_fusion


class MMFN(nn.Module):
    """Text(BERT) + Image(ResNet) -> 跨模态融合 -> 分类。

    通过 ``modality`` 参数可直接得到单模态消融结果:
    ``both`` / ``text`` / ``image``。

    开启 ``use_clip`` 后, 额外接入 CLIP 图文一致性分支 (相似度 + 投影特征)。
    """

    def __init__(
        self,
        text_model: str = "bert-base-uncased",
        image_model: str = "resnet18",
        num_classes: int = 2,
        hidden_dim: int = 256,
        fusion: str = "cross_attn",
        attn_heads: int = 4,
        dropout: float = 0.3,
        text_freeze: bool = False,
        image_freeze: bool = False,
        pretrained_image: bool = True,
        use_clip: bool = False,
        clip_feat_dim: int = 512,
        combine: str = "concat",
        clip_interaction: str = "basic",
        use_padding_mask: bool = True,
    ) -> None:
        super().__init__()
        self.use_padding_mask = use_padding_mask
        self.text_encoder = TextEncoder(text_model, hidden_dim, freeze=text_freeze, dropout=dropout)
        self.image_encoder = ImageEncoder(
            image_model, hidden_dim, pretrained=pretrained_image, freeze=image_freeze, dropout=dropout
        )
        self.fusion = build_fusion(fusion, hidden_dim, attn_heads, dropout)
        self.hidden_dim = hidden_dim

        self.use_clip = use_clip
        self.combine = combine
        if use_clip:
            self.clip_branch = CLIPConsistencyBranch(
                clip_feat_dim, hidden_dim, dropout, interaction=clip_interaction
            )
            if combine == "gated":
                self.gate = nn.Sequential(
                    nn.Linear(self.fusion.out_dim + self.clip_branch.out_dim, hidden_dim),
                    nn.Sigmoid(),
                )
                self.proj_fused = nn.Linear(self.fusion.out_dim, hidden_dim)
                self.proj_clip = nn.Linear(self.clip_branch.out_dim, hidden_dim)
                fuse_in = hidden_dim
            else:
                fuse_in = self.fusion.out_dim + self.clip_branch.out_dim
        else:
            fuse_in = self.fusion.out_dim

        self.text_head = nn.Linear(hidden_dim, num_classes)
        self.image_head = nn.Linear(hidden_dim, num_classes)
        self.fuse_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fuse_in, num_classes),
        )
        self.num_classes = num_classes

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        image: Optional[torch.Tensor] = None,
        clip_img_feat: Optional[torch.Tensor] = None,
        clip_txt_feat: Optional[torch.Tensor] = None,
        modality: str = "both",
        return_feat: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if modality == "text":
            if input_ids is None or attention_mask is None:
                raise ValueError("modality='text' 需要提供 input_ids 和 attention_mask")
            text_seq, text_pool = self.text_encoder(input_ids, attention_mask)
            return self.text_head(text_pool), (text_pool if return_feat else None)
        if modality == "image":
            if image is None:
                raise ValueError("modality='image' 需要提供 image")
            image_seq, image_pool = self.image_encoder(image)
            return self.image_head(image_pool), (image_pool if return_feat else None)

        if input_ids is None or attention_mask is None or image is None:
            raise ValueError("modality='both' 需要提供 input_ids, attention_mask 和 image")
        text_seq, text_pool = self.text_encoder(input_ids, attention_mask)
        image_seq, image_pool = self.image_encoder(image)
        fused = self.fusion(
            text_seq, text_pool, image_seq, image_pool,
            attention_mask=attention_mask if self.use_padding_mask else None,
        )
        if self.use_clip:
            if clip_img_feat is None or clip_txt_feat is None:
                raise ValueError(
                    "模型开启了 use_clip=True, 但缺少 clip_img_feat/clip_txt_feat; "
                    "请先运行 scripts/precompute_clip.py 或在推理时提供 CLIP 特征"
                )
            clip_feat = self.clip_branch(clip_img_feat, clip_txt_feat)
            if self.combine == "gated":
                g = self.gate(torch.cat([fused, clip_feat], dim=-1))
                fused = g * self.proj_fused(fused) + (1.0 - g) * self.proj_clip(clip_feat)
            else:
                fused = torch.cat([fused, clip_feat], dim=-1)
        logits, feat = self.fuse_head(fused), fused

        if return_feat:
            return logits, feat
        return logits, None

    @classmethod
    def from_config(cls, cfg: Dict) -> "MMFN":
        from ..data import num_classes as n_cls

        m = cfg["model"]
        task = cfg["data"].get("task", "binary")
        return cls(
            text_model=m["text_model"],
            image_model=m["image_model"],
            num_classes=n_cls(task),
            hidden_dim=m.get("hidden_dim", 256),
            fusion=m.get("fusion", "cross_attn"),
            attn_heads=m.get("attn_heads", 4),
            dropout=m.get("dropout", 0.3),
            text_freeze=m.get("text_freeze", False),
            image_freeze=m.get("image_freeze", False),
            use_clip=m.get("use_clip", False),
            clip_feat_dim=m.get("clip_feat_dim", 512),
            combine=m.get("combine", "concat"),
            clip_interaction=m.get("clip_interaction", "basic"),
            use_padding_mask=m.get("use_padding_mask", True),
        )
