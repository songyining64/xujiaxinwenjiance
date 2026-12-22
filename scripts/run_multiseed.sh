#!/usr/bin/env bash
# 一键挂机运行 3 种子受控验证 (防休眠 + 断点续跑 + 自动汇总 mean ± std 并写入报告)。
#
# 用法:
#   bash scripts/run_multiseed.sh
#
# 常用环境变量:
#   SEEDS="42 123 2024"         # 随机种子列表
#   EPOCHS=6                    # 统一端到端训练轮数
#   PATIENCE=3                  # 统一早停 patience
#   CLIP_EPOCHS=60              # CLIP-only MLP 训练轮数
#   OUT_ROOT=outputs/multiseed  # 输出根目录 (不覆盖原有 outputs/mmfn_*)
#   SKIP_EXISTING=1             # 1=已完成自动跳过 (支持断点续跑), 0=强制重跑
#   USE_CAFFEINATE=1            # macOS 上自动防止系统休眠
#   SKIP_REPORT=0               # 1=仅汇总不重写 report/report.md
#   LIMIT=0                     # >0 时仅用前 N 条样本 (冒烟调试用)
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

SEEDS="${SEEDS:-42 123 2024}"
EPOCHS="${EPOCHS:-6}"
PATIENCE="${PATIENCE:-3}"
CLIP_EPOCHS="${CLIP_EPOCHS:-60}"
OUT_ROOT="${OUT_ROOT:-outputs/multiseed}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
USE_CAFFEINATE="${USE_CAFFEINATE:-1}"
SKIP_REPORT="${SKIP_REPORT:-0}"
LIMIT="${LIMIT:-0}"
FIG_OUT="${FIG_OUT:-report/figures/multiseed_compare.png}"

mkdir -p "${OUT_ROOT}"

# macOS 防休眠: 自动用 caffeinate -i 重新拉起自身
if [ "${USE_CAFFEINATE}" = "1" ] && [ -z "${_MMFN_CAFFEINATED:-}" ] && command -v caffeinate >/dev/null 2>&1; then
  export _MMFN_CAFFEINATED=1
  echo ">>> 已启用 caffeinate -i 防止挂机期间系统休眠"
  exec caffeinate -i bash "$0" "$@"
fi

# 检查并按需预计算 CLIP 特征
if [ ! -f "data/processed/clip_feats_train.npz" ]; then
  echo ">>> 未检测到 CLIP 预计算特征, 先运行 precompute_clip.py"
  python3 scripts/precompute_clip.py --config configs/clip.yaml
fi

should_skip() {
  local run_name="$1"
  if [ "${SKIP_EXISTING}" = "1" ] && [ -f "${OUT_ROOT}/${run_name}/test_metrics.json" ]; then
    echo ">>> [skip] 已存在结果: ${OUT_ROOT}/${run_name}/test_metrics.json"
    return 0
  fi
  return 1
}

echo "============================================================"
echo "多种子受控验证启动"
echo "  SEEDS      = ${SEEDS}"
echo "  EPOCHS     = ${EPOCHS}  (PATIENCE=${PATIENCE}, CLIP_EPOCHS=${CLIP_EPOCHS})"
echo "  OUT_ROOT   = ${OUT_ROOT}"
echo "  LIMIT      = ${LIMIT}  (0 表示全量)"
echo "  SKIP_EXIST = ${SKIP_EXISTING}"
echo "============================================================"

for SEED in ${SEEDS}; do
  echo ""
  echo "-------------------- Seed ${SEED} --------------------"

  # 1) CLIP-only (冻结特征 + MLP, 数十秒)
  RUN_CO="clip_only_s${SEED}"
  if ! should_skip "${RUN_CO}"; then
    echo ">>> [seed=${SEED}] 训练 ${RUN_CO}"
    python3 scripts/train_clip_only.py \
      --config configs/clip.yaml \
      --run_name "${RUN_CO}" \
      --epochs "${CLIP_EPOCHS}" \
      --override "output.dir=${OUT_ROOT}" "seed=${SEED}" "data.limit=${LIMIT}"
  fi

  # 2) MMFN-CrossAttn Baseline (统一 use_padding_mask=true 与 epochs)
  RUN_BASE="baseline_s${SEED}"
  if ! should_skip "${RUN_BASE}"; then
    echo ">>> [seed=${SEED}] 训练 ${RUN_BASE}"
    python3 train.py \
      --config configs/default.yaml \
      --run_name "${RUN_BASE}" \
      --override "output.dir=${OUT_ROOT}" "seed=${SEED}" \
                 "train.epochs=${EPOCHS}" "train.early_stop_patience=${PATIENCE}" \
                 "model.use_padding_mask=true" "data.limit=${LIMIT}"
  fi

  # 3) MMFN + CLIP 门控融合 (统一 use_padding_mask=true 与 epochs)
  RUN_GATED="clip_gated_s${SEED}"
  if ! should_skip "${RUN_GATED}"; then
    echo ">>> [seed=${SEED}] 训练 ${RUN_GATED}"
    python3 train.py \
      --config configs/clip_gated.yaml \
      --run_name "${RUN_GATED}" \
      --override "output.dir=${OUT_ROOT}" "seed=${SEED}" \
                 "train.epochs=${EPOCHS}" "train.early_stop_patience=${PATIENCE}" \
                 "model.use_padding_mask=true" "data.limit=${LIMIT}"
  fi

  # 4) 后期融合集成 (CLIP-only + CLIP 门控, 验证集搜索权重与阈值)
  RUN_ENS="ens_clip_gated_s${SEED}"
  if ! should_skip "${RUN_ENS}"; then
    echo ">>> [seed=${SEED}] 运行后期融合 ${RUN_ENS}"
    python3 scripts/ensemble.py \
      --out_dir "${OUT_ROOT}" \
      --runs "${RUN_CO}" "${RUN_GATED}" \
      --run_name "${RUN_ENS}"
  fi
done

echo ""
echo ">>> 汇总多种子指标 (mean ± std) 并绘制误差棒图"
# shellcheck disable=SC2086
python3 scripts/summarize_multiseed.py --out_dir "${OUT_ROOT}" --seeds ${SEEDS} --fig_out "${FIG_OUT}"

if [ "${SKIP_REPORT}" != "1" ]; then
  echo ">>> 自动更新实验报告 report/report.md"
  python3 scripts/make_report.py
fi

echo ""
echo "全部完成。汇总结果见 ${OUT_ROOT}/summary.json 与 ${FIG_OUT}"
