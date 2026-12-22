"""文本与图像单模态编码器。"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torchvision
from transformers import AutoModel


class TextEncoder(nn.Module):
    """基于预训练 Transformer (BERT 等) 的文本编码器。

    返回:
        seq:    (B, L, d) 逐词表示, 供跨模态注意力使用
        pooled: (B, d)   [CLS] 句表示
    """

    def __init__(self, model_name: str, output_dim: int, freeze: bool = False, dropout: float = 0.1) -> None:
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden = self.bert.config.hidden_size
        if freeze:
            for p in self.bert.parameters():
                p.requires_grad = False
        self.proj = nn.Linear(hidden, output_dim)
        self.drop = nn.Dropout(dropout)
        self.out_dim = output_dim

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        seq = self.proj(out.last_hidden_state)
        seq = self.drop(seq)
        pooled = seq[:, 0]
        return seq, pooled


class ImageEncoder(nn.Module):
    """基于 torchvision CNN (ResNet) 的图像编码器。

    返回:
        seq:    (B, N, d) 空间 patch 表示 (N=7*7)
        pooled: (B, d)   全局平均池化表示
    """

    def __init__(self, model_name: str = "resnet18", output_dim: int = 256,
                 pretrained: bool = True, freeze: bool = False, dropout: float = 0.1) -> None:
        super().__init__()
        self.backbone, feat_dim = self._build_backbone(model_name, pretrained)
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.proj = nn.Linear(feat_dim, output_dim)
        self.drop = nn.Dropout(dropout)
        self.out_dim = output_dim

    @staticmethod
    def _build_backbone(model_name: str, pretrained: bool):
        if model_name == "resnet18":
            weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
            net = torchvision.models.resnet18(weights=weights)
        elif model_name == "resnet50":
            weights = torchvision.models.ResNet50_Weights.DEFAULT if pretrained else None
            net = torchvision.models.resnet50(weights=weights)
        else:
            raise ValueError(f"不支持的图像骨干: {model_name}")
        feat_dim = net.fc.in_features
        net.fc = nn.Identity()
        # 去掉最后的 avgpool 与 fc, 保留特征图
        features = nn.Sequential(*list(net.children())[:-2])
        return features, feat_dim

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(x)                 # (B, C, H, W)
        b, c, h, w = feat.shape
        seq = feat.flatten(2).transpose(1, 2)   # (B, H*W, C)
        seq = self.drop(self.proj(seq))         # (B, N, d)
        pooled = seq.mean(dim=1)                # (B, d)
        return seq, pooled
