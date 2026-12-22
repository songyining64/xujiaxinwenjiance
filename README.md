# 基于深度学习的多模态虚假新闻检测方法实现

文本 (BERT) + 图像 (ResNet) 双模态的虚假新闻检测, 含**双向跨模态注意力融合**与完整消融实验。
面向大数据工程实训, 可在 Apple Silicon (MPS) 或纯 CPU 上运行。

## 方法概览

```
文本 T --[BERT]------> 词序列 ─┐
                              ├─[双向跨模态注意力]─┐
图像 I --[ResNet18]--> patch ──┘                    ├─> MLP ─> 真实/虚假
文本/图像 --[冻结CLIP]--> 相似度+差异+投影 ----------┘
```

- 文本编码器: `bert-base-uncased`
- 图像编码器: `resnet18` (ImageNet 预训练)
- 融合方式: `cross_attn` (双向跨模态注意力) / `concat` (拼接基线)
- **图文一致性**: 冻结 CLIP 计算文本/图像联合嵌入的相似度与差异 (单种子 `seed=42` 下相对基线 Macro-F1 +0.0243 / AUC +0.0333, 未做多种子显著性检验)
- 支持单模态消融: `--modality text|image|both`

## 环境准备

```bash
python3 -m pip install -r requirements.txt
# 国内网络建议使用 HuggingFace 镜像 (脚本已自动设置)
export HF_ENDPOINT=https://hf-mirror.com
```

## 快速开始

```bash
# 1. 下载并准备数据 (Fakeddit 子集, 约 500MB)
python3 scripts/download_data.py

# 2. 训练主模型 (文本+图像, 跨模态注意力)
python3 train.py --config configs/default.yaml --run_name mmfn_fakeddit

# 3. 评估 / 推理 (需先完成上方训练步骤生成 outputs/.../best_model.pt)
python3 evaluate.py --ckpt outputs/mmfn_fakeddit/best_model.pt
python3 predict.py  --ckpt outputs/mmfn_fakeddit/best_model.pt \
    --text "some headline" --image data/raw/images/xxxx.jpg

# 推理 CLIP 门控融合模型 (自动计算单条样本 CLIP 特征并输出余弦相似度)
python3 predict.py --config configs/clip_gated.yaml \
    --ckpt outputs/mmfn_clip_gated/best_model.pt \
    --text "some headline" --image data/raw/images/xxxx.jpg
```

> **仓库内容说明**: 受 GitHub 文件体积限制, 仓库仅包含代码、配置、测试、实验报告及轻量图表/指标 (JSON/PNG/TXT), **不包含**原始数据集 (`data/`)、预训练权重 (`models/`)、模型 checkpoint (`outputs/*/best_model.pt`) 与预测缓存 (`*.npz`)。运行 `evaluate.py` / `predict.py` / `ensemble.py` 前, 请先按"快速开始"下载数据并完成对应训练。

## 消融实验

```bash
# 仅文本
python3 train.py --modality text  --run_name mmfn --override train.epochs=6
# 仅图像
python3 train.py --modality image --run_name mmfn --override train.epochs=6
# 拼接融合
python3 train.py --run_name mmfn_concat --override model.fusion=concat train.epochs=6
# 优化版 (阈值调优 + 冻结微调 + 正则加强)
python3 train.py --config configs/optimized.yaml --run_name mmfn_opt

# 一键跑完全部实验并生成报告
bash scripts/run_all.sh
```

## 优化项 (configs/optimized.yaml)

| 优化 | 配置项 | 说明 |
|---|---|---|
| 阈值调优 | `train.tune_threshold: true`<br>`train.threshold_metric: macro_f1` | 在验证集扫描阈值最大化 Macro-F1 (兼顾真实/虚假两类), 测试时应用 (二分类) |
| 冻结-解冻微调 | `train.freeze_text_epochs: 1` | 前 1 轮冻结 BERT 只训头部, 之后解冻微调 |
| 正则加强 | `train.label_smoothing: 0.05`<br>`train.weight_decay: 0.03` | 缓解过拟合 |

训练结束后 `outputs/<run>/threshold.json` 保存最优阈值, `evaluate.py` 会自动读取。

单独衡量阈值调优增益 (不重训):

```bash
python3 scripts/tune_threshold.py --ckpt outputs/mmfn_fakeddit/best_model.pt --run_name mmfn_thr
```

## CLIP 图文一致性

用冻结的 CLIP 计算文本/图像嵌入, 把**余弦相似度**与**逐元素差异**作为显式的"图文是否匹配"信号。
CLIP 特征离线预计算一次, 训练时只跑轻量投影分支, 速度接近基线。

```bash
# 1. 预计算 CLIP 特征 (下载模型约 580MB, 国内走镜像)
python3 scripts/precompute_clip.py --config configs/clip.yaml
# 2. 训练
python3 train.py --config configs/clip.yaml --run_name mmfn_clip
```

配置默认使用 HuggingFace 名称 `openai/clip-vit-base-patch32` (脚本自动设置 `hf-mirror.com` 下载); 若仓库根目录存在 `models/clip-vit-base-patch32`, 会自动优先复用本地权重。也可手动预下载到本地:

```bash
huggingface-cli download openai/clip-vit-base-patch32 \
  --local-dir models/clip-vit-base-patch32
```

门控融合 (自适应用 CLIP 一致性加权跨模态注意力):

```bash
python3 train.py --config configs/clip_gated.yaml --run_name mmfn_clip_gated
# 仅做验证集阈值调优 (不重训)
python3 scripts/tune_threshold.py --config configs/clip_gated.yaml \
    --ckpt outputs/mmfn_clip_gated/best_model.pt --run_name mmfn_clip_gated_thr
# 改进版 v2 (padding mask + 完整图文交互向量)
python3 train.py --config configs/clip_v2.yaml --run_name mmfn_clip_v2
```

CLIP-only 消融基线、后期融合集成与可视化分析:

```bash
# 仅用冻结 CLIP 特征 + 轻量 MLP (数十秒即可训练完)
python3 scripts/train_clip_only.py --config configs/clip.yaml --run_name clip_only
# 验证集搜索权重与阈值, 融合两个模型的预测概率
python3 scripts/ensemble.py --runs clip_only mmfn_clip_gated \
    --config configs/clip.yaml configs/clip_gated.yaml --run_name ens_clip_gated
# 生成 ROC 对比、CLIP 相似度分布与分类别准确率图
python3 scripts/analyze_results.py
```

## 多种子稳定性验证 (挂机一键跑)

统一 `use_padding_mask=true`、相同 `epochs` 与早停策略, 对 `CLIP-only`、`MMFN-CrossAttn (baseline)`、`MMFN + CLIP 门控融合` 与 `后期融合集成` 4 组核心实验跑 3 个固定随机种子 (`42 / 123 / 2024`), 自动计算 `mean ± std` 与同种子配对差值并写入报告:

```bash
# macOS 自动启用 caffeinate 防休眠, 支持断点续跑 (不覆盖原有 outputs/mmfn_*)
bash scripts/run_multiseed.sh

# 自定义种子 / 轮数 (示例)
SEEDS="42 123 2024" EPOCHS=6 PATIENCE=3 bash scripts/run_multiseed.sh

# 仅重新汇总并刷新图表 (不重训)
python3 scripts/summarize_multiseed.py --out_dir outputs/multiseed --seeds 42 123 2024
python3 scripts/make_report.py
```

## 目录结构

```
├── configs/                  # 超参数配置 (default/optimized/clip/clip_gated/clip_v2)
├── src/
│   ├── data.py               # 数据集与 DataLoader
│   ├── models/               # 文本/图像编码器、融合、CLIP 分支、MMFN
│   ├── engine.py             # 训练/评估循环与学习率调度
│   ├── metrics.py            # 指标与阈值搜索
│   └── plots.py              # 曲线与混淆矩阵
├── scripts/
│   ├── download_data.py      # 数据下载
│   ├── precompute_clip.py    # CLIP 特征预计算
│   ├── train_clip_only.py    # CLIP-only 基线
│   ├── tune_threshold.py     # 验证集阈值调优
│   ├── ensemble.py           # 两模型后期融合
│   ├── analyze_results.py    # ROC / 相似度 / 分类别分析图
│   ├── run_multiseed.sh      # 3 种子受控验证一键挂机脚本 (防休眠+断点续跑)
│   ├── summarize_multiseed.py # 多种子 mean ± std 与配对差值汇总
│   ├── run_all.sh            # 一键实验
│   └── make_report.py        # 生成实验报告
├── tests/test_smoke.py       # 核心模块冒烟测试
├── train.py / evaluate.py / predict.py
└── report/report.md          # 实验报告与分析图 (report/figures/)
```

## 常用配置覆盖

```bash
python3 train.py --override \
  data.task=binary \
  model.text_model=distilbert-base-uncased \
  model.fusion=cross_attn \
  train.batch_size=16 train.epochs=8
```

## 数据说明

默认使用 `ams-99/fakeddit_9k` (Fakeddit 子集):
`text` (新闻标题) + `image_path` (配图) + `6_way_label`。
二分类下 `0=true` 为真实, `1~5` 为虚假。
