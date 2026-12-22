#!/usr/bin/env python3
"""汇总多种子受控实验结果 (mean ± std), 计算同种子配对差值并绘制误差棒对比图。

用法::

    python3 scripts/summarize_multiseed.py --out_dir outputs/multiseed --seeds 42 123 2024
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.plots import plt  # noqa: E402  (复用中文字体设置)

# key -> (展示名, 目录前缀)
MODEL_SPECS = [
    ("baseline", "MMFN-CrossAttn (baseline)", "baseline"),
    ("clip_gated", "MMFN + CLIP 一致性 (门控融合)", "clip_gated"),
    ("clip_only", "CLIP-only (冻结特征 + MLP)", "clip_only"),
    ("ens_clip_gated", "后期融合集成 (CLIP-only + 门控)", "ens_clip_gated"),
]

METRICS = ["acc", "precision_fake", "recall_fake", "f1_fake", "f1_macro", "f1_real", "auc"]
PAIR_METRICS = ["f1_macro", "acc", "auc"]
PAIR_SPECS = [
    ("clip_gated", "baseline", "MMFN+CLIP门控 vs Baseline"),
    ("clip_only", "clip_gated", "CLIP-only vs MMFN+CLIP门控"),
    ("ens_clip_gated", "clip_only", "后期融合集成 vs CLIP-only"),
    ("ens_clip_gated", "baseline", "后期融合集成 vs Baseline"),
]


def _read_json(path: Path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _stats(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {
        "mean": float(arr.mean()),
        "std": std,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def summarize(out_dir: Path, seeds: List[int]) -> Dict[str, Any]:
    """扫描 out_dir 下的多种子实验结果并生成结构化统计字典。"""
    models: Dict[str, Any] = {}
    raw_by_key: Dict[str, Dict[int, Dict[str, float]]] = {}

    for key, label, prefix in MODEL_SPECS:
        per_seed: Dict[str, Dict[str, float]] = {}
        epochs_run: Dict[str, int] = {}
        raw_by_key[key] = {}
        for s in seeds:
            run_dir = out_dir / f"{prefix}_s{s}"
            m = _read_json(run_dir / "test_metrics.json")
            if not m:
                continue
            per_seed[str(s)] = {mk: float(m[mk]) for mk in METRICS if mk in m}
            raw_by_key[key][s] = per_seed[str(s)]
            h = _read_json(run_dir / "history.json")
            if isinstance(h, list) and h:
                epochs_run[str(s)] = len(h)

        metric_stats = {
            mk: _stats([per_seed[str(s)][mk] for s in seeds if str(s) in per_seed and mk in per_seed[str(s)]])
            for mk in METRICS
        }
        models[key] = {
            "label": label,
            "prefix": prefix,
            "n_seeds": len(per_seed),
            "seeds": [s for s in seeds if str(s) in per_seed],
            "epochs_run": epochs_run,
            "metrics": metric_stats,
            "per_seed": per_seed,
        }

    pairs: List[Dict[str, Any]] = []
    for a, b, title in PAIR_SPECS:
        common = [s for s in seeds if s in raw_by_key.get(a, {}) and s in raw_by_key.get(b, {})]
        diffs: Dict[str, Any] = {}
        for mk in PAIR_METRICS:
            vals = [raw_by_key[a][s][mk] - raw_by_key[b][s][mk] for s in common if mk in raw_by_key[a][s] and mk in raw_by_key[b][s]]
            per_s = {
                str(s): float(raw_by_key[a][s][mk] - raw_by_key[b][s][mk])
                for s in common
                if mk in raw_by_key[a][s] and mk in raw_by_key[b][s]
            }
            diffs[mk] = {**_stats(vals), "per_seed": per_s}
        pairs.append({
            "a": a,
            "b": b,
            "title": title,
            "n_seeds": len(common),
            "seeds": common,
            "diffs": diffs,
        })

    return {
        "out_dir": str(out_dir),
        "requested_seeds": [int(s) for s in seeds],
        "models": models,
        "pairs": pairs,
    }


def plot_multiseed(summary: Dict[str, Any], fig_out: Path) -> None:
    show = [(k, v) for k, v in summary["models"].items() if v["n_seeds"] > 0]
    if not show:
        return
    short_names = {
        "baseline": "CrossAttn\n(baseline)",
        "clip_gated": "MMFN+CLIP\n(门控融合)",
        "clip_only": "CLIP-only\n(冻结+MLP)",
        "ens_clip_gated": "后期融合集成",
    }
    labels = [short_names.get(k, v["label"]) for k, v in show]
    metrics_plot = [("acc", "Acc"), ("f1_macro", "Macro-F1"), ("auc", "AUC")]
    x = np.arange(len(show))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for i, (mk, mlabel) in enumerate(metrics_plot):
        means = [v["metrics"][mk]["mean"] for _, v in show]
        stds = [v["metrics"][mk]["std"] for _, v in show]
        bars = ax.bar(
            x + (i - 1) * width,
            means,
            width,
            yerr=stds,
            capsize=4,
            label=mlabel,
            alpha=0.9,
        )
        for rect, mu in zip(bars, means):
            if np.isfinite(mu):
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    rect.get_height() + 0.008,
                    f"{mu:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )

    all_vals = [
        v["metrics"][mk]["mean"] - v["metrics"][mk]["std"]
        for _, v in show
        for mk, _ in metrics_plot
        if np.isfinite(v["metrics"][mk]["mean"])
    ]
    ymin = max(0.0, min(all_vals) - 0.08) if all_vals else 0.0
    ax.set_ylim(ymin, 1.02)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("测试集得分")
    n_req = len(summary["requested_seeds"])
    ax.set_title(f"多种子受控实验对比 (mean ± std, 目标种子数={n_req})")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_out, dpi=150)
    plt.close(fig)


def format_markdown(summary: Dict[str, Any]) -> str:
    lines = [
        "| 模型 | 种子数 | Acc | F1(fake) | Macro-F1 | AUC |",
        "|---|---|---|---|---|---|",
    ]
    for _, info in summary["models"].items():
        if info["n_seeds"] == 0:
            lines.append(f"| {info['label']} | 0 | - | - | - | - |")
            continue

        def cell(mk: str) -> str:
            st = info["metrics"][mk]
            if not np.isfinite(st["mean"]):
                return "-"
            if info["n_seeds"] == 1:
                return f"{st['mean']:.4f}"
            return f"{st['mean']:.4f} ± {st['std']:.4f}"

        lines.append(
            f"| {info['label']} | {info['n_seeds']} | {cell('acc')} | {cell('f1_fake')} | "
            f"{cell('f1_macro')} | {cell('auc')} |"
        )
    return "\n".join(lines)


def parse_args():
    p = argparse.ArgumentParser(description="汇总多种子实验结果 (mean ± std)")
    p.add_argument("--out_dir", default="outputs/multiseed")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024])
    p.add_argument("--fig_out", default="report/figures/multiseed_compare.png")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(out_dir, args.seeds)
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    fig_out = Path(args.fig_out)
    plot_multiseed(summary, fig_out)

    print("=== 多种子汇总 (mean ± std) ===")
    print(format_markdown(summary))
    print("\n=== 同种子配对差值 ===")
    for p in summary["pairs"]:
        if p["n_seeds"] == 0:
            continue
        f1d = p["diffs"]["f1_macro"]
        aucd = p["diffs"]["auc"]
        accd = p["diffs"]["acc"]
        print(
            f"- {p['title']} (n={p['n_seeds']}): "
            f"Macro-F1 {f1d['mean']:+.4f} ± {f1d['std']:.4f}, "
            f"Acc {accd['mean']:+.4f} ± {accd['std']:.4f}, "
            f"AUC {aucd['mean']:+.4f} ± {aucd['std']:.4f}"
        )
    print(f"\n已保存汇总: {summary_path}")
    print(f"已保存图表: {fig_out}")


if __name__ == "__main__":
    main()
