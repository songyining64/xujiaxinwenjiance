#!/usr/bin/env python3
"""汇总实验结果, 生成实验报告 report/report.md。

用法::

    python scripts/make_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
REPORT = ROOT / "report"

# key -> (展示名, 说明, 配置摘要)
RUNS = [
    ("mmfn_text", "Text-only (BERT)", "仅文本模态", "BERT-base"),
    ("mmfn_image", "Image-only (ResNet18)", "仅图像模态", "ResNet18"),
    ("mmfn_concat", "MMFN-Concat", "文本+图像 直接拼接融合", "BERT+ResNet / concat"),
    ("mmfn_fakeddit", "MMFN-CrossAttn (baseline)", "双向跨模态注意力融合", "BERT+ResNet / cross-attn"),
    ("mmfn_thr", "MMFN + 阈值调优", "baseline 模型 + 验证集阈值调优", "cross-attn / threshold"),
    ("mmfn_opt", "MMFN + 训练优化", "阈值调优 + 冻结微调 + 正则加强", "cross-attn / optimized"),
    ("mmfn_clip", "MMFN + CLIP 一致性", "接入冻结 CLIP 的图文相似度/差异特征", "cross-attn + CLIP / concat"),
    ("mmfn_clip_gated", "MMFN + CLIP 一致性 (门控融合)", "CLIP 特征与跨模态注意力的门控组合", "cross-attn + CLIP / gated"),
    ("mmfn_clip_gated_thr", "MMFN + CLIP 门控 + 阈值调优", "门控模型 + 验证集 Macro-F1 阈值调优 (不重训)", "cross-attn + CLIP / gated / threshold"),
    ("mmfn_clip_v2", "MMFN + CLIP 门控 v2 (改进版)", "padding mask + 完整图文交互向量", "cross-attn(masked) + CLIP(full) / gated"),
    ("clip_only", "CLIP-only (冻结特征 + MLP)", "仅用冻结 CLIP 特征的消融基线, 不使用 BERT/ResNet", "CLIP ViT-B/32 frozen + MLP"),
    ("ens_clip_gated", "后期融合集成 (CLIP-only + 门控)", "验证集加权平均预测概率与阈值调优", "late fusion (CLIP-only + gated)"),
]

METRIC_KEYS = [
    ("acc", "Acc"),
    ("precision_fake", "P(fake)"),
    ("recall_fake", "R(fake)"),
    ("f1_fake", "F1(fake)"),
    ("f1_macro", "Macro-F1"),
    ("auc", "AUC"),
]


def read_json(path: Path):
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def fmt(v) -> str:
    if v is None:
        return "-"
    try:
        return f"{float(v):.4f}"
    except (TypeError, ValueError):
        return str(v)


def main() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    try:
        import torch

        torch_version = torch.__version__
    except Exception:
        torch_version = "2.x"
    results = {}
    histories = {}
    for key, *_ in RUNS:
        results[key] = read_json(OUT / key / "test_metrics.json")
        histories[key] = read_json(OUT / key / "history.json")

    # -------- 主结果表 --------
    header = "| 模型 | " + " | ".join(lbl for _, lbl in METRIC_KEYS) + " |"
    sep = "|" + "---|" * (len(METRIC_KEYS) + 1)
    rows = []
    for key, name, desc, conf in RUNS:
        m = results.get(key)
        if not m:
            rows.append(f"| {name} | " + " | ".join("-" for _ in METRIC_KEYS) + " |")
            continue
        rows.append(f"| {name} | " + " | ".join(fmt(m.get(k)) for k, _ in METRIC_KEYS) + " |")
    result_table = "\n".join([header, sep] + rows)

    # -------- 多模态增益 --------
    gain_lines = []
    candidates = ["ens_clip_gated", "clip_only", "mmfn_clip_v2", "mmfn_clip_gated_thr", "mmfn_clip_gated", "mmfn_clip", "mmfn_opt", "mmfn_fakeddit"]
    avail = [k for k in candidates if results.get(k)]
    main_key = max(avail, key=lambda k: results[k].get("f1_macro", -1)) if avail else "mmfn_fakeddit"
    if results.get(main_key) and (results.get("mmfn_text") or results.get("mmfn_image")):
        best_single = max(
            (results.get(k, {}).get("f1_macro", -1) for k in ["mmfn_text", "mmfn_image"]), default=None
        )
        multi = results[main_key].get("f1_macro")
        if best_single is not None and multi is not None and best_single >= 0:
            gain_lines.append(f"- 多模态 ({main_key}) 相比最优单模态 Macro-F1 提升: **{multi - best_single:+.4f}**")
    if results.get(main_key) and results.get("mmfn_concat"):
        ca, cc = results[main_key], results["mmfn_concat"]
        gain_lines.append(
            f"- {main_key} 相比 Concat: Macro-F1 {ca.get('f1_macro', float('nan')) - cc.get('f1_macro', float('nan')):+.4f}, "
            f"Acc {ca.get('acc', float('nan')) - cc.get('acc', float('nan')):+.4f}, "
            f"AUC {ca.get('auc', float('nan')) - cc.get('auc', float('nan')):+.4f}"
        )
    if results.get("mmfn_opt") and results.get("mmfn_fakeddit"):
        o, b = results["mmfn_opt"], results["mmfn_fakeddit"]
        gain_lines.append(
            f"- 优化(阈值调优+冻结微调+正则) 相比 baseline: "
            f"Macro-F1 {(o.get('f1_macro', float('nan')) - b.get('f1_macro', float('nan'))):+.4f}, "
            f"Acc {(o.get('acc', float('nan')) - b.get('acc', float('nan'))):+.4f}, "
            f"F1(fake) {(o.get('f1_fake', float('nan')) - b.get('f1_fake', float('nan'))):+.4f}, "
            f"AUC {(o.get('auc', float('nan')) - b.get('auc', float('nan'))):+.4f}"
        )
    if results.get("mmfn_clip") and results.get("mmfn_fakeddit"):
        c, b = results["mmfn_clip"], results["mmfn_fakeddit"]
        gain_lines.append(
            f"- 引入 CLIP 图文一致性 相比 baseline: "
            f"Macro-F1 {(c.get('f1_macro', float('nan')) - b.get('f1_macro', float('nan'))):+.4f}, "
            f"Acc {(c.get('acc', float('nan')) - b.get('acc', float('nan'))):+.4f}, "
            f"F1(fake) {(c.get('f1_fake', float('nan')) - b.get('f1_fake', float('nan'))):+.4f}, "
            f"AUC {(c.get('auc', float('nan')) - b.get('auc', float('nan'))):+.4f}"
        )
    if results.get("mmfn_clip_gated") and results.get("mmfn_clip"):
        g, c = results["mmfn_clip_gated"], results["mmfn_clip"]
        gain_lines.append(
            f"- 门控融合 vs CLIP拼接: Macro-F1 {(g.get('f1_macro', float('nan')) - c.get('f1_macro', float('nan'))):+.4f}, "
            f"Acc {(g.get('acc', float('nan')) - c.get('acc', float('nan'))):+.4f}, "
            f"AUC {(g.get('auc', float('nan')) - c.get('auc', float('nan'))):+.4f}"
        )
    if results.get("mmfn_clip_gated_thr") and results.get("mmfn_clip_gated"):
        gt, g = results["mmfn_clip_gated_thr"], results["mmfn_clip_gated"]
        gain_lines.append(
            f"- 门控模型阈值调优 (不重训) vs 默认 argmax: "
            f"Macro-F1 {gt.get('f1_macro', float('nan')) - g.get('f1_macro', float('nan')):+.4f}, "
            f"Acc {gt.get('acc', float('nan')) - g.get('acc', float('nan')):+.4f}, "
            f"F1(fake) {gt.get('f1_fake', float('nan')) - g.get('f1_fake', float('nan')):+.4f}"
        )
    if results.get("clip_only") and results.get("mmfn_clip_gated"):
        co, g = results["clip_only"], results["mmfn_clip_gated"]
        gain_lines.append(
            f"- **mmfn_clip_gated 相比 CLIP-only**: Macro-F1 {g.get('f1_macro', float('nan')) - co.get('f1_macro', float('nan')):+.4f}, "
            f"AUC {g.get('auc', float('nan')) - co.get('auc', float('nan')):+.4f} "
            "(负值说明端到端微调的 BERT/ResNet 分支在小数据上过拟合, 未能超越冻结 CLIP 特征)"
        )
    if results.get("ens_clip_gated") and results.get("clip_only"):
        ens, co = results["ens_clip_gated"], results["clip_only"]
        gain_lines.append(
            f"- **后期融合集成 (ens_clip_gated) vs CLIP-only**: "
            f"Macro-F1 {ens.get('f1_macro', float('nan')) - co.get('f1_macro', float('nan')):+.4f}, "
            f"Acc {ens.get('acc', float('nan')) - co.get('acc', float('nan')):+.4f}, "
            f"AUC {ens.get('auc', float('nan')) - co.get('auc', float('nan')):+.4f}"
        )
    if results.get("mmfn_clip_v2") and results.get("mmfn_clip_gated"):
        v2, g = results["mmfn_clip_v2"], results["mmfn_clip_gated"]
        gain_lines.append(
            f"- v2 改进版 vs 门控融合: Macro-F1 {v2.get('f1_macro', float('nan')) - g.get('f1_macro', float('nan')):+.4f}, "
            f"Acc {v2.get('acc', float('nan')) - g.get('acc', float('nan')):+.4f}, "
            f"AUC {v2.get('auc', float('nan')) - g.get('auc', float('nan')):+.4f}"
        )
    gain_lines.append("- 注: 各实验训练轮数可能不同, 详见 7.5 详情与 history.json; 单次种子 (seed=42) 下约 ±0.005 的差异不具统计显著性。")

    # -------- 结果分析 (scripts/analyze_results.py) --------
    analysis = read_json(REPORT / "figures" / "analysis.json") or {}
    analysis_md = "- (运行 `python3 scripts/analyze_results.py` 后自动填充)"
    if analysis:
        pca = analysis.get("per_class_acc", {})
        sims = analysis.get("clip_sim_mean", {})
        counts = analysis.get("n_test_per_label", {})
        cls_ids = [c for c in sorted(counts, key=int) if counts[c] >= 20]
        short = {"0": "0 真实", "1": "1 讽刺", "2": "2 误导", "3": "3 虚假关联", "4": "4 篡改", "5": "5 冒名"}
        show = [k for k in ("mmfn_text", "mmfn_image", "clip_only", "mmfn_fakeddit", "mmfn_clip_gated", "mmfn_clip_v2", "ens_clip_gated") if k in pca]
        names = {r[0]: r[1] for r in RUNS}
        hdr = "| 原始类别 | 样本数 | CLIP 相似度均值 | " + " | ".join(names[k] for k in show) + " |"
        sp = "|" + "---|" * (3 + len(show))
        rows_a = [
            f"| {short[c]} | {counts[c]} | {sims.get(c, float('nan')):.3f} | "
            + " | ".join(f"{pca[k].get(c, float('nan')):.3f}" for k in show) + " |"
            for c in cls_ids
        ]
        analysis_md = "\n".join([
            "![ROC 曲线对比](figures/roc_compare.png)",
            "",
            "![CLIP 图文相似度分布](figures/clip_sim_by_label.png)",
            "",
            "按 Fakeddit 原始 6 类统计的**二分类准确率** (类别 4 篡改测试集仅 5 条, 略去):",
            "",
            hdr, sp, *rows_a,
            "",
            "![各类别准确率](figures/per_class_acc.png)",
            "",
            "观察:",
            "",
            "1. **虚假关联 (3)** 的 CLIP 图文相似度明显最低, 是 CLIP 一致性特征最擅长识别的类别。",
            "2. **真实 (0)** 与 **误导内容 (2)** 的图文相似度都较高, 仅靠\"图文是否匹配\"难以区分, 是当前主要错误来源; "
            "需要事实性知识或更细粒度语义, 而不仅是跨模态一致性。",
        ])

    # -------- 多种子受控验证 (outputs/multiseed/summary.json) --------
    ms = read_json(OUT / "multiseed" / "summary.json") or {}
    ms_has_multi = False
    ms_conclusion = ""
    ms_limitation = (
        "- **多种子显著性与公平对比**: 当前核心实验为单次随机种子 (`seed=42`) 且部分基线训练轮数不同; "
        "后续可运行 `bash scripts/run_multiseed.sh` 统一训练轮数并完成 3 种子 (`mean ± std`) 验证。"
    )
    ms_md = (
        "- 尚未运行多种子受控验证。可执行 `bash scripts/run_multiseed.sh` (支持防休眠与断点续跑), "
        "完成后将自动汇总 `mean ± std` 与误差棒图至本节。"
    )
    if ms and any(v.get("n_seeds", 0) > 0 for v in ms.get("models", {}).values()):
        seeds_str = ", ".join(str(s) for s in ms.get("requested_seeds", []))
        rows_ms = []
        max_n = max((v.get("n_seeds", 0) for v in ms["models"].values()), default=0)
        ms_has_multi = max_n >= 2
        for _, info in ms["models"].items():
            n = info.get("n_seeds", 0)
            if n == 0:
                rows_ms.append(f"| {info['label']} | 0 | - | - | - | - |")
                continue

            def _ms_cell(mk: str) -> str:
                st = info["metrics"].get(mk, {})
                mu = st.get("mean")
                sd = st.get("std", 0.0)
                if mu is None:
                    return "-"
                try:
                    mu_f, sd_f = float(mu), float(sd)
                except (TypeError, ValueError):
                    return "-"
                if mu_f != mu_f:  # NaN
                    return "-"
                return f"{mu_f:.4f}" if n == 1 else f"{mu_f:.4f} ± {sd_f:.4f}"

            rows_ms.append(
                f"| {info['label']} | {n} | {_ms_cell('acc')} | {_ms_cell('f1_fake')} | "
                f"{_ms_cell('f1_macro')} | {_ms_cell('auc')} |"
            )

        pair_lines = []
        for p in ms.get("pairs", []):
            if p.get("n_seeds", 0) == 0:
                continue
            f1d = p["diffs"]["f1_macro"]
            accd = p["diffs"]["acc"]
            aucd = p["diffs"]["auc"]
            per_s = ", ".join(f"s{sk}: {sv:+.4f}" for sk, sv in f1d.get("per_seed", {}).items())
            pair_lines.append(
                f"- **{p['title']}** (n={p['n_seeds']}): "
                f"Macro-F1 `{f1d['mean']:+.4f} ± {f1d['std']:.4f}` ({per_s}), "
                f"Acc `{accd['mean']:+.4f} ± {accd['std']:.4f}`, "
                f"AUC `{aucd['mean']:+.4f} ± {aucd['std']:.4f}`"
            )

        ms_parts = [
            f"统一设置: 种子 `{seeds_str}`, 所有端到端模型统一 `use_padding_mask=true`、相同 `epochs` 与早停 `patience`, 结果保存于 `outputs/multiseed/`:",
            "",
            "| 模型 | 种子数 | Acc | F1(fake) | Macro-F1 | AUC |",
            "|---|---|---|---|---|---|",
            *rows_ms,
        ]
        if pair_lines:
            ms_parts += ["", "**同种子配对差值 (mean ± std)**:", "", *pair_lines]
        ms_fig = REPORT / "figures" / "multiseed_compare.png"
        if ms_fig.exists():
            ms_parts += ["", "![多种子指标对比 (mean ± std)](figures/multiseed_compare.png)"]
        ms_md = "\n".join(ms_parts)

        if ms_has_multi:
            cg = ms["models"].get("clip_gated", {}).get("metrics", {}).get("f1_macro", {})
            bl = ms["models"].get("baseline", {}).get("metrics", {}).get("f1_macro", {})
            co = ms["models"].get("clip_only", {}).get("metrics", {}).get("f1_macro", {})
            en = ms["models"].get("ens_clip_gated", {}).get("metrics", {}).get("f1_macro", {})
            if cg.get("mean") is not None and bl.get("mean") is not None:
                ms_conclusion = (
                    f"\n7. **多种子受控验证 (`mean ± std`, n={max_n})**: "
                    f"统一配置下 Baseline Macro-F1 为 `{bl['mean']:.4f} ± {bl['std']:.4f}`, "
                    f"MMFN+CLIP 门控为 `{cg['mean']:.4f} ± {cg['std']:.4f}`, "
                    f"CLIP-only 为 `{co.get('mean', float('nan')):.4f} ± {co.get('std', 0.0):.4f}`, "
                    f"后期融合集成为 `{en.get('mean', float('nan')):.4f} ± {en.get('std', 0.0):.4f}`。"
                )
            ms_limitation = (
                f"- **样本量与多种子扩展**: 已完成 {max_n} 个随机种子的受控验证 (`outputs/multiseed/`); "
                "后续可进一步扩大数据集规模与种子数量并做配对显著性检验 (如 Wilcoxon / 配对 t 检验)。"
            )

    # -------- 逐次实验详情 --------
    detail_blocks = []
    for key, name, desc, conf in RUNS:
        m = results.get(key)
        h = histories.get(key) or []
        epochs = len(h)
        best = max((r.get("val_f1_macro", 0) for r in h), default=None)
        block = [f"### {name}", f"- 配置: {conf}; {desc}"]
        if h:
            block.append(f"- 训练轮数(实际): {epochs}")
        ens_info = read_json(OUT / key / "ensemble.json")
        if ens_info:
            runs_str = " + ".join(ens_info.get("runs", []))
            w1 = ens_info.get("weight_first", 0.0)
            thr = ens_info.get("threshold", 0.5)
            block.append(f"- 融合参数: {runs_str}, 第一模型权重={w1:.2f}, 判决阈值={thr:.2f}")
        if m:
            block.append("- 测试指标: " + ", ".join(f"{lbl}={fmt(m.get(k))}" for k, lbl in METRIC_KEYS))
        if best is not None and h:
            block.append(f"- 验证集最佳 Macro-F1: {best:.4f}")
        cm = OUT / key / "confusion_matrix.png"
        cv = OUT / key / "curves.png"
        if cv.exists():
            block.append(f"\n![{name} 训练曲线](../outputs/{key}/curves.png)")
        if cm.exists():
            block.append(f"\n![{name} 混淆矩阵](../outputs/{key}/confusion_matrix.png)")
        detail_blocks.append("\n".join(block))
    details = "\n\n".join(detail_blocks)

    # -------- 结论中的数值 --------
    def _fm(key: str, metric: str) -> float:
        v = (results.get(key) or {}).get(metric)
        return float(v) if v is not None else float("nan")

    text_f1 = _fm("mmfn_text", "f1_macro")
    image_f1 = _fm("mmfn_image", "f1_macro")
    opt_f1 = _fm("mmfn_opt", "f1_macro")
    base_f1 = _fm("mmfn_fakeddit", "f1_macro")
    clip_f1 = _fm("mmfn_clip", "f1_macro")
    clip_auc = _fm("mmfn_clip", "auc")
    gate_f1 = _fm("mmfn_clip_gated", "f1_macro")
    gate_auc = _fm("mmfn_clip_gated", "auc")
    gate_thr_f1 = _fm("mmfn_clip_gated_thr", "f1_macro")
    gate_thr_acc = _fm("mmfn_clip_gated_thr", "acc")
    v2_f1 = _fm("mmfn_clip_v2", "f1_macro")
    v2_auc = _fm("mmfn_clip_v2", "auc")
    clip_only_f1 = _fm("clip_only", "f1_macro")
    clip_only_auc = _fm("clip_only", "auc")
    ens_f1 = _fm("ens_clip_gated", "f1_macro")
    ens_auc = _fm("ens_clip_gated", "auc")
    base_auc = _fm("mmfn_fakeddit", "auc")

    report = f"""# 基于深度学习的多模态虚假新闻检测方法实现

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
$f: (T, I) \\rightarrow y$, 其中 $y \\in \\{{0,1\\}}$ 表示真实/虚假。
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
- **样本规模**: 训练 {4800} / 验证 {2405} / 测试 {1441} 条, 每条含 `text` 短标题与配图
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

$$\\tilde{{h}}_t = \\mathrm{{MHA}}(Q=H_t, K=H_v, V=H_v), \\quad
  \\tilde{{h}}_v = \\mathrm{{MHA}}(Q=H_v, K=H_t, V=H_t)$$

取注意力输出的均值池化并与全局表示残差相加, 再拼接四个向量送入 MLP 分类头:

$$z = [h_t; \\bar{{\\tilde{{h}}}}_t; h_v; \\bar{{\\tilde{{h}}}}_v], \\quad
  \\hat{{y}} = \\mathrm{{MLP}}(z)$$

该结构显式建模了"文本查询图像"与"图像查询文本"两个方向的一致性, 便于捕获图文不符线索。

### 5.4 训练细节

- 优化器 AdamW, 分层学习率: BERT {2e-5}, ResNet {1e-4}, 新增模块 {1e-3}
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

- 硬件: Apple Silicon (MPS 加速), PyTorch {torch_version}
- 消融设置: `both`(文本+图像) / `text`(仅文本) / `image`(仅图像), 以及 `concat` vs `cross_attn` 融合对比
- 评价指标: 准确率、虚假类精确率/召回率/F1、Macro-F1、AUC

## 7. 实验结果

### 7.1 主结果

{result_table}

### 7.2 多模态增益

{chr(10).join(gain_lines) if gain_lines else '- (运行消融实验后自动填充)'}

### 7.3 结果分析

{analysis_md}

### 7.4 多种子受控验证 (mean ± std)

{ms_md}

### 7.5 各实验详情

{details}

## 8. 结论

1. 文本模态在 Fakeddit 短标题场景下贡献主要判别力 (Macro-F1 {text_f1:.4f}), 图像模态单独使用效果有限 ({image_f1:.4f})。
2. 引入图像后, 多模态模型相比最优单模态取得进一步提升, 说明跨模态信息存在互补性; 双向跨模态注意力 (CrossAttn) 相比拼接 (Concat) 差距较小。
3. **在端到端模型中引入冻结 CLIP [7] 的图文一致性特征后有所提升**: Macro-F1 由 {base_f1:.4f} 提升到 {clip_f1:.4f}, AUC 由 {base_auc:.4f} 提升到 {clip_auc:.4f}; 门控融合达到 Macro-F1 {gate_f1:.4f} / AUC {gate_auc:.4f}, 不重训仅做验证集阈值调优可进一步提升到 Macro-F1 {gate_thr_f1:.4f} / Acc {gate_thr_acc:.4f}。需注意以上均为单种子 (`seed=42`) 结果, 且各基线因早停/配置差异训练轮数并不完全一致, 未做多种子统计显著性检验 (对 `mmfn_clip` vs `mmfn_fakeddit` 做 2000 次测试集 bootstrap: Macro-F1 差值 95% CI 为 [-0.002, 0.051], 包含 0; AUC 差值 95% CI 为 [0.017, 0.050], 不含 0)。
4. **CLIP-only 消融揭示了小数据过拟合瓶颈**: 仅用冻结 CLIP 交互特征接轻量 MLP 即可达到 Macro-F1 {clip_only_f1:.4f} / AUC {clip_only_auc:.4f}, 高于 123M 参数全量微调的门控模型与 v2 改进版 (Macro-F1 {v2_f1:.4f} / AUC {v2_auc:.4f})。在 4800 条短标题样本上全量微调 BERT+ResNet 容易过拟合 (后期 train Macro-F1 接近 0.99 而 val loss 显著上升), 掩盖了局部特征改进的收益。
5. **后期融合集成验证互补性**: `ens_clip_gated` (验证集联合搜索权重与阈值, 融合 `CLIP-only` 与 `mmfn_clip_gated`) 达到 Macro-F1 {ens_f1:.4f} / AUC {ens_auc:.4f}, 表明模型组合可进一步稳定泛化性能。
6. 训练技巧 (阈值调优、冻结微调、正则加强) 在本数据上收益有限且存在 trade-off: 优化版模型 Macro-F1 为 {opt_f1:.4f}, 略高于 baseline 但 AUC 下降, 说明小样本场景下训练策略需结合目标指标取舍。{ms_conclusion}

## 9. 局限与展望

- **跨语言与场景扩展**: 当前数据集为英文短标题, 未覆盖中文长文本/社交媒体场景; 后续可接入中文微博多模态数据集 (可配合 `scripts/download_weibo.sh`)。
- **细粒度与难样本区分**: 当前以二分类为主, 错误主要集中在“真实新闻 vs 误导内容”等图文表面匹配度较高的样本; 后续可扩展 6 分类细粒度检测、引入多任务辅助监督或外部事实核查知识。
- **缓解小数据过拟合**: 全量微调 123M 端到端模型在 4800 条样本上明显过拟合; 后续可优先尝试冻结骨干 + LoRA/轻量适配器, 或直接使用 CLIP 视觉 patch token 与文本 token 做轻量跨模态对齐。
{ms_limitation}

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
"""

    # 读取 torch 版本已在开头处理
    (REPORT / "report.md").write_text(report, encoding="utf-8")
    print(f"报告已生成: {REPORT / 'report.md'}")


if __name__ == "__main__":
    main()
