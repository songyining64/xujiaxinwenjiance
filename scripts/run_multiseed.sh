#!/usr/bin/env bash
# 运行 3 个随机种子 (42 / 123 / 2024) 的对比实验, 结果保存到 outputs/multiseed/
# 用法: bash scripts/run_multiseed.sh
set -e
cd "$(dirname "$0")/.."
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

SEEDS="${SEEDS:-42 123 2024}"
EPOCHS="${EPOCHS:-6}"
OUT_ROOT="outputs/multiseed"
mkdir -p "$OUT_ROOT"

if [ ! -f "data/processed/clip_feats_train.npz" ]; then
  python3 scripts/precompute_clip.py --config configs/clip.yaml
fi

for SEED in $SEEDS; do
  echo "===== seed=$SEED ====="

  if [ ! -f "$OUT_ROOT/clip_only_s$SEED/test_metrics.json" ]; then
    python3 scripts/train_clip_only.py --config configs/clip.yaml \
      --run_name "clip_only_s$SEED" --override "output.dir=$OUT_ROOT" "seed=$SEED"
  fi

  if [ ! -f "$OUT_ROOT/baseline_s$SEED/test_metrics.json" ]; then
    python3 train.py --config configs/default.yaml --run_name "baseline_s$SEED" \
      --override "output.dir=$OUT_ROOT" "seed=$SEED" "train.epochs=$EPOCHS" \
      "train.early_stop_patience=3" "model.use_padding_mask=true"
  fi

  if [ ! -f "$OUT_ROOT/clip_gated_s$SEED/test_metrics.json" ]; then
    python3 train.py --config configs/clip_gated.yaml --run_name "clip_gated_s$SEED" \
      --override "output.dir=$OUT_ROOT" "seed=$SEED" "train.epochs=$EPOCHS" \
      "train.early_stop_patience=3" "model.use_padding_mask=true"
  fi

  if [ ! -f "$OUT_ROOT/ens_clip_gated_s$SEED/test_metrics.json" ]; then
    python3 scripts/ensemble.py --out_dir "$OUT_ROOT" \
      --runs "clip_only_s$SEED" "clip_gated_s$SEED" --run_name "ens_clip_gated_s$SEED"
  fi
done

python3 scripts/summarize_multiseed.py --out_dir "$OUT_ROOT" --seeds $SEEDS
python3 scripts/make_report.py
echo "完成, 结果见 $OUT_ROOT/summary.json 与 report/report.md"
