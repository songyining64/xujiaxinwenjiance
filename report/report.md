# 基于深度学习的多模态虚假新闻检测方法实现

## 实验报告

> 本报告由 `scripts/make_report.py` 依据 `outputs/` 下的真实训练结果自动生成。

---

## 1. 研究背景与意义

随着社交媒体的普及, 虚假新闻 (Fake News) 借助图片、短视频等富媒体形式快速传播,
仅依赖文本的单模态检测方法容易被"图文不符"(文本真实但配图张冠李戴、或图片真实但标题断章取义)的样本欺骗。
**多模态虚假新闻检测**通过联合建模新闻的文本与配图, 挖掘跨模态一致性/矛盾性, 已成为该领域的主流方向。

本项目的目标是: 在公开多模态数据集上, 复现并实现一套端到端的"文本 + 图像"虚假新闻检测方法,
并通过消融实验验证多模态融合的有效性。

## 2. 问题定义

给定一条新闻样本 $x = (T, I)$, 其中 $T$ 为文本, $I$ 为配图, 模型需学习映射
$f: (T, I) \rightarrow y$, 其中 $y \in \{0,1\}$ 表示真实/虚假。
本项目采用 **二分类** 设定: Fakeddit 标签 0 (true) 视为真实, 其余类别 (讽刺、误导、虚假关联、篡改、冒名) 统一视为虚假。

## 3. 相关工作

| 方法 | 核心思想 | 模态 |
|---|---|---|
| EANN (KDD'18) [1] | 事件对抗网络, 去除事件特有特征 | 文+图 |
| MVAE (WWW'19) [2] | 多模态变分自编码器重建 | 文+图 |
| SpotFake (BigMM'19) [3] | BERT + 预训练图像网络拼接 | 文+图 |
| SAFE (PAKDD'20) [4] | 文本-图像相似度感知融合 | 文+图 |
| CAFE (WWW'22) [5] | 跨模态模糊性学习 | 文+图 |
| 本项目 MMFN | BERT + ResNet + 双向跨模态注意力 | 文+图 |

## 4. 数据集

- **数据集**: `ams-99/fakeddit_9k` (Fakeddit [6] 子集, 已缓存图片)
- **样本规模**: 训练 4800 / 验证 2405 / 测试 1441 条, 每条含 `text` 短标题与配图
- **标签**: 原始 6 分类 (0 真实, 1 讽刺, 2 误导, 3 虚假关联, 4 篡改, 5 冒名), 本项目映射为二分类
- **获取方式**: `python scripts/download_data.py` (国内自动走 HuggingFace 镜像)
- **重复数据说明**: 经核查, 测试集与训练集之间存在 **19 行图片路径重复** (涉及 10 张唯一图片, 占测试集 1.3%) 及 **13 行文本重复**; 比例较小, 但在更严格的评测设定下建议按图片哈希分组划分或剔除重复样本。

## 5. 方法

### 5.1 整体结构

```
文本 T --[BERT]--> 词序列 H_t (L×d) ─┐
                                    ├─[双向跨模态注意力]─> 融合表示 ─> 分类器 ─> 真实/虚假
图像 I --[ResNet]--> patch序列 H_v (N×d) ┘
```

### 5.2 单模态编码

- **文本编码器**: 预训练 `bert-base-uncased`, 取最后一层 [CLS] 作为句表示, 并保留逐词表示用于跨模态交互。
- **图像编码器**: 预训练 `ResNet-18`, 取 `layer4` 输出的 7×7 特征图, 展平为 49 个 patch 表示。

### 5.3 双向跨模态注意力融合

设投影到公共维度 $d=256$ 的文本/图像序列分别为 $H_t, H_v$, 全局表示 $h_t, h_v$:

$$\tilde{h}_t = \mathrm{MHA}(Q=H_t, K=H_v, V=H_v), \quad
  \tilde{h}_v = \mathrm{MHA}(Q=H_v, K=H_t, V=H_t)$$

取注意力输出的均值池化并与全局表示残差相加, 再拼接四个向量送入 MLP 分类头:

$$z = [h_t; \bar{\tilde{h}}_t; h_v; \bar{\tilde{h}}_v], \quad
  \hat{y} = \mathrm{MLP}(z)$$

该结构显式建模了"文本查询图像"与"图像查询文本"两个方向的一致性, 便于捕获图文不符线索。

### 5.4 训练细节

- 优化器 AdamW, 分层学习率: BERT 2e-05, ResNet 0.0001, 新增模块 0.001
- 线性 warmup + 衰减, 梯度裁剪 1.0, Dropout 0.3
- 类别不均衡: 加权交叉熵 (按训练集类别频率取倒数)
- 早停: 监控验证集 Macro-F1, patience=3

### 5.5 CLIP 图文一致性分支 (本文主要改进)

借助冻结的 CLIP (ViT-B/32) 计算文本与配图在联合嵌入空间中的表示, 得到余弦相似度 `sim` 与逐元素差异 `diff`, 作为"图文是否一致"的显式信号, 连同投影后的图像/文本嵌入拼接到融合表示后再分类:

```
组合向量 z = [ fused ; sim ; diff ; proj(clip_img) ; proj(clip_txt) ]
```

CLIP 编码器冻结, 其特征由 `scripts/precompute_clip.py` 离线预计算一次, 训练时仅更新轻量投影层, 几乎不增加训练开销。

## 6. 实验设置

- 硬件: Apple Silicon (MPS 加速), PyTorch 2.8.0
- 消融设置: `both`(文本+图像) / `text`(仅文本) / `image`(仅图像), 以及 `concat` vs `cross_attn` 融合对比
- 评价指标: 准确率、虚假类精确率/召回率/F1、Macro-F1、AUC

## 7. 实验结果

### 7.1 主结果

| 模型 | Acc | P(fake) | R(fake) | F1(fake) | Macro-F1 | AUC |
|---|---|---|---|---|---|---|
| Text-only (BERT) | 0.8334 | 0.9135 | 0.8756 | 0.8942 | 0.7517 | 0.8535 |
| Image-only (ResNet18) | 0.7224 | 0.8637 | 0.7772 | 0.8182 | 0.6158 | 0.7411 |
| MMFN-Concat | 0.8543 | 0.9072 | 0.9119 | 0.9096 | 0.7673 | 0.8817 |
| MMFN-CrossAttn (baseline) | 0.8598 | 0.9044 | 0.9231 | 0.9137 | 0.7705 | 0.8794 |
| MMFN + 阈值调优 | 0.8598 | 0.9058 | 0.9214 | 0.9135 | 0.7718 | 0.8794 |
| MMFN + 训练优化 | 0.8605 | 0.9100 | 0.9171 | 0.9135 | 0.7763 | 0.8599 |
| MMFN + CLIP 一致性 | 0.8619 | 0.9332 | 0.8921 | 0.9121 | 0.7948 | 0.9127 |
| MMFN + CLIP 一致性 (门控融合) | 0.8640 | 0.9341 | 0.8938 | 0.9135 | 0.7977 | 0.9132 |
| MMFN + CLIP 门控 + 阈值调优 | 0.8751 | 0.9208 | 0.9240 | 0.9224 | 0.8011 | 0.9132 |
| MMFN + CLIP 门控 v2 (改进版) | 0.8619 | 0.9300 | 0.8955 | 0.9125 | 0.7928 | 0.9100 |
| CLIP-only (冻结特征 + MLP) | 0.8876 | 0.9242 | 0.9370 | 0.9305 | 0.8180 | 0.9266 |
| 后期融合集成 (CLIP-only + 门控) | 0.8973 | 0.9174 | 0.9585 | 0.9375 | 0.8248 | 0.9312 |

### 7.2 多模态增益

- 多模态 (ens_clip_gated) 相比最优单模态 Macro-F1 提升: **+0.0731**
- ens_clip_gated 相比 Concat: Macro-F1 +0.0575, Acc +0.0430, AUC +0.0496
- 优化(阈值调优+冻结微调+正则) 相比 baseline: Macro-F1 +0.0059, Acc +0.0007, F1(fake) -0.0001, AUC -0.0195
- 引入 CLIP 图文一致性 相比 baseline: Macro-F1 +0.0243, Acc +0.0021, F1(fake) -0.0015, AUC +0.0333
- 门控融合 vs CLIP拼接: Macro-F1 +0.0029, Acc +0.0021, AUC +0.0005
- 门控模型阈值调优 (不重训) vs 默认 argmax: Macro-F1 +0.0034, Acc +0.0111, F1(fake) +0.0089
- **mmfn_clip_gated 相比 CLIP-only**: Macro-F1 -0.0203, AUC -0.0135 (负值说明端到端微调的 BERT/ResNet 分支在小数据上过拟合, 未能超越冻结 CLIP 特征)
- **后期融合集成 (ens_clip_gated) vs CLIP-only**: Macro-F1 +0.0068, Acc +0.0097, AUC +0.0046
- v2 改进版 vs 门控融合: Macro-F1 -0.0048, Acc -0.0021, AUC -0.0032
- 注: 各实验训练轮数可能不同, 详见 7.5 详情与 history.json; 单次种子 (seed=42) 下约 ±0.005 的差异不具统计显著性。

### 7.3 结果分析

![ROC 曲线对比](figures/roc_compare.png)

![CLIP 图文相似度分布](figures/clip_sim_by_label.png)

按 Fakeddit 原始 6 类统计的**二分类准确率** (类别 4 篡改测试集仅 5 条, 略去):

| 原始类别 | 样本数 | CLIP 相似度均值 | Text-only (BERT) | Image-only (ResNet18) | CLIP-only (冻结特征 + MLP) | MMFN-CrossAttn (baseline) | MMFN + CLIP 一致性 (门控融合) | MMFN + CLIP 门控 v2 (改进版) | 后期融合集成 (CLIP-only + 门控) |
|---|---|---|---|---|---|---|---|---|---|
| 0 真实 | 283 | 0.293 | 0.661 | 0.498 | 0.686 | 0.601 | 0.742 | 0.724 | 0.647 |
| 1 讽刺 | 281 | 0.279 | 0.897 | 0.804 | 0.947 | 0.940 | 0.915 | 0.900 | 0.964 |
| 2 误导 | 280 | 0.252 | 0.771 | 0.707 | 0.889 | 0.836 | 0.782 | 0.850 | 0.918 |
| 3 虚假关联 | 295 | 0.198 | 0.888 | 0.681 | 0.949 | 0.939 | 0.915 | 0.878 | 0.969 |
| 5 冒名 | 297 | 0.286 | 0.939 | 0.909 | 0.963 | 0.973 | 0.956 | 0.949 | 0.980 |

![各类别准确率](figures/per_class_acc.png)

观察:

1. **虚假关联 (3)** 的 CLIP 图文相似度明显最低, 是 CLIP 一致性特征最擅长识别的类别。
2. **真实 (0)** 与 **误导内容 (2)** 的图文相似度都较高, 仅靠"图文是否匹配"难以区分, 是当前主要错误来源; 需要事实性知识或更细粒度语义, 而不仅是跨模态一致性。

### 7.4 多种子受控验证 (mean ± std)

统一设置: 种子 `42, 123, 2024`, 所有端到端模型统一 `use_padding_mask=true`、相同 `epochs` 与早停 `patience`, 结果保存于 `outputs/multiseed/`:

| 模型 | 种子数 | Acc | F1(fake) | Macro-F1 | AUC |
|---|---|---|---|---|---|
| MMFN-CrossAttn (baseline) | 3 | 0.8503 ± 0.0051 | 0.9068 ± 0.0037 | 0.7635 ± 0.0052 | 0.8684 ± 0.0108 |
| MMFN + CLIP 一致性 (门控融合) | 3 | 0.8582 ± 0.0104 | 0.9093 ± 0.0078 | 0.7918 ± 0.0079 | 0.9054 ± 0.0078 |
| CLIP-only (冻结特征 + MLP) | 3 | 0.8864 ± 0.0020 | 0.9301 ± 0.0010 | 0.8137 ± 0.0053 | 0.9222 ± 0.0039 |
| 后期融合集成 (CLIP-only + 门控) | 3 | 0.8894 ± 0.0022 | 0.9318 ± 0.0021 | 0.8193 ± 0.0047 | 0.9236 ± 0.0052 |

**同种子配对差值 (mean ± std)**:

- **MMFN+CLIP门控 vs Baseline** (n=3): Macro-F1 `+0.0284 ± 0.0034` (s42: +0.0249, s123: +0.0284, s2024: +0.0318), Acc `+0.0079 ± 0.0080`, AUC `+0.0370 ± 0.0151`
- **CLIP-only vs MMFN+CLIP门控** (n=3): Macro-F1 `+0.0219 ± 0.0082` (s42: +0.0307, s123: +0.0205, s2024: +0.0144), Acc `+0.0282 ± 0.0096`, AUC `+0.0168 ± 0.0098`
- **后期融合集成 vs CLIP-only** (n=3): Macro-F1 `+0.0056 ± 0.0077` (s42: +0.0045, s123: +0.0137, s2024: -0.0016), Acc `+0.0030 ± 0.0004`, AUC `+0.0014 ± 0.0055`
- **后期融合集成 vs Baseline** (n=3): Macro-F1 `+0.0558 ± 0.0097` (s42: +0.0601, s123: +0.0627, s2024: +0.0447), Acc `+0.0391 ± 0.0029`, AUC `+0.0553 ± 0.0103`

![多种子指标对比 (mean ± std)](figures/multiseed_compare.png)

### 7.5 各实验详情

### Text-only (BERT)
- 配置: BERT-base; 仅文本模态
- 训练轮数(实际): 4
- 测试指标: Acc=0.8334, P(fake)=0.9135, R(fake)=0.8756, F1(fake)=0.8942, Macro-F1=0.7517, AUC=0.8535
- 验证集最佳 Macro-F1: 0.7579

![Text-only (BERT) 训练曲线](../outputs/mmfn_text/curves.png)

![Text-only (BERT) 混淆矩阵](../outputs/mmfn_text/confusion_matrix.png)

### Image-only (ResNet18)
- 配置: ResNet18; 仅图像模态
- 训练轮数(实际): 4
- 测试指标: Acc=0.7224, P(fake)=0.8637, R(fake)=0.7772, F1(fake)=0.8182, Macro-F1=0.6158, AUC=0.7411
- 验证集最佳 Macro-F1: 0.6551

![Image-only (ResNet18) 训练曲线](../outputs/mmfn_image/curves.png)

![Image-only (ResNet18) 混淆矩阵](../outputs/mmfn_image/confusion_matrix.png)

### MMFN-Concat
- 配置: BERT+ResNet / concat; 文本+图像 直接拼接融合
- 训练轮数(实际): 4
- 测试指标: Acc=0.8543, P(fake)=0.9072, R(fake)=0.9119, F1(fake)=0.9096, Macro-F1=0.7673, AUC=0.8817
- 验证集最佳 Macro-F1: 0.7808

![MMFN-Concat 训练曲线](../outputs/mmfn_concat/curves.png)

![MMFN-Concat 混淆矩阵](../outputs/mmfn_concat/confusion_matrix.png)

### MMFN-CrossAttn (baseline)
- 配置: BERT+ResNet / cross-attn; 双向跨模态注意力融合
- 训练轮数(实际): 6
- 测试指标: Acc=0.8598, P(fake)=0.9044, R(fake)=0.9231, F1(fake)=0.9137, Macro-F1=0.7705, AUC=0.8794
- 验证集最佳 Macro-F1: 0.7756

![MMFN-CrossAttn (baseline) 训练曲线](../outputs/mmfn_fakeddit/curves.png)

![MMFN-CrossAttn (baseline) 混淆矩阵](../outputs/mmfn_fakeddit/confusion_matrix.png)

### MMFN + 阈值调优
- 配置: cross-attn / threshold; baseline 模型 + 验证集阈值调优
- 训练轮数(实际): 6
- 测试指标: Acc=0.8598, P(fake)=0.9058, R(fake)=0.9214, F1(fake)=0.9135, Macro-F1=0.7718, AUC=0.8794
- 验证集最佳 Macro-F1: 0.7756

![MMFN + 阈值调优 混淆矩阵](../outputs/mmfn_thr/confusion_matrix.png)

### MMFN + 训练优化
- 配置: cross-attn / optimized; 阈值调优 + 冻结微调 + 正则加强
- 训练轮数(实际): 8
- 测试指标: Acc=0.8605, P(fake)=0.9100, R(fake)=0.9171, F1(fake)=0.9135, Macro-F1=0.7763, AUC=0.8599
- 验证集最佳 Macro-F1: 0.7749

![MMFN + 训练优化 训练曲线](../outputs/mmfn_opt/curves.png)

![MMFN + 训练优化 混淆矩阵](../outputs/mmfn_opt/confusion_matrix.png)

### MMFN + CLIP 一致性
- 配置: cross-attn + CLIP / concat; 接入冻结 CLIP 的图文相似度/差异特征
- 训练轮数(实际): 5
- 测试指标: Acc=0.8619, P(fake)=0.9332, R(fake)=0.8921, F1(fake)=0.9121, Macro-F1=0.7948, AUC=0.9127
- 验证集最佳 Macro-F1: 0.7951

![MMFN + CLIP 一致性 训练曲线](../outputs/mmfn_clip/curves.png)

![MMFN + CLIP 一致性 混淆矩阵](../outputs/mmfn_clip/confusion_matrix.png)

### MMFN + CLIP 一致性 (门控融合)
- 配置: cross-attn + CLIP / gated; CLIP 特征与跨模态注意力的门控组合
- 训练轮数(实际): 6
- 测试指标: Acc=0.8640, P(fake)=0.9341, R(fake)=0.8938, F1(fake)=0.9135, Macro-F1=0.7977, AUC=0.9132
- 验证集最佳 Macro-F1: 0.7941

![MMFN + CLIP 一致性 (门控融合) 训练曲线](../outputs/mmfn_clip_gated/curves.png)

![MMFN + CLIP 一致性 (门控融合) 混淆矩阵](../outputs/mmfn_clip_gated/confusion_matrix.png)

### MMFN + CLIP 门控 + 阈值调优
- 配置: cross-attn + CLIP / gated / threshold; 门控模型 + 验证集 Macro-F1 阈值调优 (不重训)
- 训练轮数(实际): 6
- 测试指标: Acc=0.8751, P(fake)=0.9208, R(fake)=0.9240, F1(fake)=0.9224, Macro-F1=0.8011, AUC=0.9132
- 验证集最佳 Macro-F1: 0.7941

![MMFN + CLIP 门控 + 阈值调优 混淆矩阵](../outputs/mmfn_clip_gated_thr/confusion_matrix.png)

### MMFN + CLIP 门控 v2 (改进版)
- 配置: cross-attn(masked) + CLIP(full) / gated; padding mask + 完整图文交互向量
- 训练轮数(实际): 6
- 测试指标: Acc=0.8619, P(fake)=0.9300, R(fake)=0.8955, F1(fake)=0.9125, Macro-F1=0.7928, AUC=0.9100
- 验证集最佳 Macro-F1: 0.7906

![MMFN + CLIP 门控 v2 (改进版) 训练曲线](../outputs/mmfn_clip_v2/curves.png)

![MMFN + CLIP 门控 v2 (改进版) 混淆矩阵](../outputs/mmfn_clip_v2/confusion_matrix.png)

### CLIP-only (冻结特征 + MLP)
- 配置: CLIP ViT-B/32 frozen + MLP; 仅用冻结 CLIP 特征的消融基线, 不使用 BERT/ResNet
- 训练轮数(实际): 22
- 测试指标: Acc=0.8876, P(fake)=0.9242, R(fake)=0.9370, F1(fake)=0.9305, Macro-F1=0.8180, AUC=0.9266
- 验证集最佳 Macro-F1: 0.8321

![CLIP-only (冻结特征 + MLP) 训练曲线](../outputs/clip_only/curves.png)

![CLIP-only (冻结特征 + MLP) 混淆矩阵](../outputs/clip_only/confusion_matrix.png)

### 后期融合集成 (CLIP-only + 门控)
- 配置: late fusion (CLIP-only + gated); 验证集加权平均预测概率与阈值调优
- 融合参数: clip_only + mmfn_clip_gated, 第一模型权重=0.60, 判决阈值=0.39
- 测试指标: Acc=0.8973, P(fake)=0.9174, R(fake)=0.9585, F1(fake)=0.9375, Macro-F1=0.8248, AUC=0.9312

![后期融合集成 (CLIP-only + 门控) 混淆矩阵](../outputs/ens_clip_gated/confusion_matrix.png)

## 8. 结论

1. 文本模态在 Fakeddit 短标题场景下贡献主要判别力 (Macro-F1 0.7517), 图像模态单独使用效果有限 (0.6158)。
2. 引入图像后, 多模态模型相比最优单模态取得进一步提升, 说明跨模态信息存在互补性; 双向跨模态注意力 (CrossAttn) 相比拼接 (Concat) 差距较小。
3. **在端到端模型中引入冻结 CLIP [7] 的图文一致性特征后有所提升**: Macro-F1 由 0.7705 提升到 0.7948, AUC 由 0.8794 提升到 0.9127; 门控融合达到 Macro-F1 0.7977 / AUC 0.9132, 不重训仅做验证集阈值调优可进一步提升到 Macro-F1 0.8011 / Acc 0.8751。需注意以上均为单种子 (`seed=42`) 结果, 且各基线因早停/配置差异训练轮数并不完全一致, 未做多种子统计显著性检验 (对 `mmfn_clip` vs `mmfn_fakeddit` 做 2000 次测试集 bootstrap: Macro-F1 差值 95% CI 为 [-0.002, 0.051], 包含 0; AUC 差值 95% CI 为 [0.017, 0.050], 不含 0)。
4. **CLIP-only 消融揭示了小数据过拟合瓶颈**: 仅用冻结 CLIP 交互特征接轻量 MLP 即可达到 Macro-F1 0.8180 / AUC 0.9266, 高于 123M 参数全量微调的门控模型与 v2 改进版 (Macro-F1 0.7928 / AUC 0.9100)。在 4800 条短标题样本上全量微调 BERT+ResNet 容易过拟合 (后期 train Macro-F1 接近 0.99 而 val loss 显著上升), 掩盖了局部特征改进的收益。
5. **后期融合集成验证互补性**: `ens_clip_gated` (验证集联合搜索权重与阈值, 融合 `CLIP-only` 与 `mmfn_clip_gated`) 达到 Macro-F1 0.8248 / AUC 0.9312, 表明模型组合可进一步稳定泛化性能。
6. 训练技巧 (阈值调优、冻结微调、正则加强) 在本数据上收益有限且存在 trade-off: 优化版模型 Macro-F1 为 0.7763, 略高于 baseline 但 AUC 下降, 说明小样本场景下训练策略需结合目标指标取舍。
7. **多种子受控验证 (`mean ± std`, n=3)**: 统一配置下 Baseline Macro-F1 为 `0.7635 ± 0.0052`, MMFN+CLIP 门控为 `0.7918 ± 0.0079`, CLIP-only 为 `0.8137 ± 0.0053`, 后期融合集成为 `0.8193 ± 0.0047`。

## 9. 局限与展望

- **跨语言与场景扩展**: 当前数据集为英文短标题, 未覆盖中文长文本/社交媒体场景; 后续可接入中文微博多模态数据集 (可配合 `scripts/download_weibo.sh`)。
- **细粒度与难样本区分**: 当前以二分类为主, 错误主要集中在“真实新闻 vs 误导内容”等图文表面匹配度较高的样本; 后续可扩展 6 分类细粒度检测、引入多任务辅助监督或外部事实核查知识。
- **缓解小数据过拟合**: 全量微调 123M 端到端模型在 4800 条样本上明显过拟合; 后续可优先尝试冻结骨干 + LoRA/轻量适配器, 或直接使用 CLIP 视觉 patch token 与文本 token 做轻量跨模态对齐。
- **样本量与多种子扩展**: 已完成 3 个随机种子的受控验证 (`outputs/multiseed/`); 后续可进一步扩大数据集规模与种子数量并做配对显著性检验 (如 Wilcoxon / 配对 t 检验)。

## 10. 参考文献

1. Wang Y, Ma F, Jin Z, et al. EANN: Event adversarial neural networks for multi-modal fake news detection[C]//Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining. 2018: 849-857.
2. Khattar D, Goud J S, Gupta M, et al. MVAE: Multimodal variational autoencoder for fake news detection[C]//The World Wide Web Conference (WWW). 2019: 2915-2921.
3. Singhal S, Shah R R, Chakraborty T, et al. SpotFake: A multi-modal framework for fake news detection[C]//IEEE Fifth International Conference on Multimedia Big Data (BigMM). 2019: 39-47.
4. Zhou X, Wu J, Zafarani R. SAFE: Similarity-aware multi-modal fake news detection[C]//Advances in Knowledge Discovery and Data Mining (PAKDD). Springer, 2020: 354-367.
5. Chen Y, Li D, Zhang P, et al. Cross-modal ambiguity learning for multimodal fake news detection[C]//Proceedings of the ACM Web Conference (WWW). 2022: 2897-2905.
6. Nakamura K, Levy S, Wang W Y. Fakeddit: A new multimodal benchmark dataset for fine-grained fake news detection[C]//Proceedings of the 12th Language Resources and Evaluation Conference (LREC). 2020: 6149-6157.
7. Radford A, Kim J W, Hallacy C, et al. Learning transferable visual models from natural language supervision[C]//International Conference on Machine Learning (ICML). PMLR, 2021: 8748-8763.

## 附录: 项目结构

```
.
├── configs/default.yaml      # 全部超参数
├── src/                      # 模型与数据管道
├── train.py / evaluate.py / predict.py
├── scripts/download_data.py  # 数据下载
└── report/report.md          # 本报告
```
