#!/usr/bin/env bash
# 下载微博多模态谣言数据集 (Kaggle)。
#
# 前置: 需要 Kaggle 账号 + API Token
#   1) 注册/登录 https://www.kaggle.com
#   2) 右上角头像 -> Settings -> API -> "Create New Token"(会下载 kaggle.json)
#   3) mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
#
# 然后运行: bash scripts/download_weibo.sh
set -e
cd "$(dirname "$0")/.."

KAGGLE="$HOME/Library/Python/3.9/bin/kaggle"
[ -x "$KAGGLE" ] || KAGGLE="kaggle"

if [ ! -f "$HOME/.kaggle/kaggle.json" ]; then
  echo "未找到 ~/.kaggle/kaggle.json, 请先按脚本头部说明配置 Kaggle API Token"
  exit 1
fi

# 候选数据集 (按需选择一个):
#   yangzhou32/weibo-version-1multimodel-supplement   微博 V1 多模态(图片补充) ~11GB, 下载最多
#   jituoli/weibo-multimodal-rumor-dataset            微博多模态谣言 ~7GB
#   raghvendrat/weibo-dataset-and-twitter-dataset-news 微博+Twitter 新闻 ~1.4GB
DATASET="${DATASET:-yangzhou32/weibo-version-1multimodel-supplement}"
OUT="data/weibo_dl"
mkdir -p "$OUT"

echo ">>> 下载 $DATASET 到 $OUT"
"$KAGGLE" datasets download -d "$DATASET" -p "$OUT" --unzip

echo ">>> 下载完成, 目录结构:"
find "$OUT" -maxdepth 2 | head -50
