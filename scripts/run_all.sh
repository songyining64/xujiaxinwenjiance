#!/usr/bin/env bash
# 一键运行全部实验并生成报告。
# 用法: bash scripts/run_all.sh
set -e
cd "$(dirname "$0")/.."
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

EPOCHS="${EPOCHS:-6}"

echo ">>> [1/12] 主模型: CrossAttn (text+image)"
python3 train.py --run_name mmfn_fakeddit --override train.epochs="${EPOCHS}"

echo ">>> [2/12] 消融: 仅文本"
python3 train.py --modality text --run_name mmfn --override train.epochs="${EPOCHS}"

echo ">>> [3/12] 消融: 仅图像"
python3 train.py --modality image --run_name mmfn --override train.epochs="${EPOCHS}"

echo ">>> [4/12] 消融: Concat 融合"
python3 train.py --run_name mmfn_concat --override model.fusion=concat train.epochs="${EPOCHS}"

echo ">>> [5/12] 阈值调优 (不重训)"
python3 scripts/tune_threshold.py --config configs/default.yaml \
  --ckpt outputs/mmfn_fakeddit/best_model.pt --run_name mmfn_thr

echo ">>> [6/12] 优化版: 阈值调优 + 冻结微调 + 正则加强"
python3 train.py --config configs/optimized.yaml --run_name mmfn_opt

echo ">>> [7/12] CLIP 图文一致性: 预计算特征 + 拼接融合"
python3 scripts/precompute_clip.py --config configs/clip.yaml
python3 train.py --config configs/clip.yaml --run_name mmfn_clip

echo ">>> [8/12] CLIP 图文一致性: 门控融合"
python3 train.py --config configs/clip_gated.yaml --run_name mmfn_clip_gated

echo ">>> [9/12] CLIP 门控 + 阈值调优 (不重训)"
python3 scripts/tune_threshold.py --config configs/clip_gated.yaml \
  --ckpt outputs/mmfn_clip_gated/best_model.pt --run_name mmfn_clip_gated_thr

echo ">>> [10/12] CLIP 门控 v2 (padding mask + 完整图文交互)"
python3 train.py --config configs/clip_v2.yaml --run_name mmfn_clip_v2

echo ">>> [11/12] CLIP-only 基线"
python3 scripts/train_clip_only.py --config configs/clip.yaml --run_name clip_only

echo ">>> [12/12] 后期融合集成 (CLIP-only + CLIP 门控)"
python3 scripts/ensemble.py --runs clip_only mmfn_clip_gated \
  --config configs/clip.yaml configs/clip_gated.yaml --run_name ens_clip_gated

echo ">>> 生成分析图与实验报告"
python3 scripts/analyze_results.py
python3 scripts/make_report.py
echo "全部完成。结果见 outputs/ 与 report/report.md"
