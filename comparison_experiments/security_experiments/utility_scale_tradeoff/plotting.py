"""Paper-oriented PNG/PDF plots for fixed-query security--utility scans."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np

from comparison_experiments.security_experiments.utility_scale_tradeoff.config import VARIANTS


def plot_all(rows: Sequence[dict[str, Any]], results_root: Path, summary_dir: Path) -> list[Path]:
    summary_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for key, title, ylabel, reference in (
        ("recall_at_5", "Recall@5", "Recall@5 (higher is better)", None),
        ("mrr_at_5", "MRR@5", "MRR@5 (higher is better)", None),
        ("mean_end_to_end_query_time", "End-to-End Query Latency", "Seconds (lower is better)", None),
        ("vector_dim", "Protected Vector Dimension", "Dimension", None),
        ("sensitive_target_recall_at_5", "Sensitive Target Exposure", "Target Recall@5 (lower is better)", None),
        ("linkage_top1_recovery_rate", "Vector Linkage Top-1 Recovery", "Recovery rate (lower is better)", None),
        ("attribute_roc_auc", "Attribute-Inference ROC-AUC", "ROC-AUC (lower is better)", 0.5),
        ("membership_roc_auc", "Membership-Inference ROC-AUC", "ROC-AUC (lower is better)", 0.5),
    ):
        paths.extend(_line_plot(rows, key, title, ylabel, summary_dir / _slug(key), reference))
    paths.extend(_pareto(rows, summary_dir / "security_utility_pareto"))
    paths.extend(_utility_latency(rows, summary_dir / "utility_latency_tradeoff"))
    for variant in VARIANTS.values():
        variant_rows = [row for row in rows if row.get("scheme_name") == variant.scheme_name]
        if not variant_rows:
            continue
        directory = results_root / variant.scheme_name.replace(" ", "_").replace("-", "_")
        for key, title, ylabel, reference in (
            ("recall_at_5", "Recall@5", "Recall@5 (higher is better)", None),
            ("mrr_at_5", "MRR@5", "MRR@5 (higher is better)", None),
            ("mean_end_to_end_query_time", "End-to-End Query Latency", "Seconds (lower is better)", None),
            ("sensitive_target_recall_at_5", "Sensitive Target Exposure", "Target Recall@5 (lower is better)", None),
            ("linkage_top1_recovery_rate", "Vector Linkage Top-1 Recovery", "Recovery rate (lower is better)", None),
            ("attribute_roc_auc", "Attribute-Inference ROC-AUC", "ROC-AUC (lower is better)", 0.5),
            ("membership_roc_auc", "Membership-Inference ROC-AUC", "ROC-AUC (lower is better)", 0.5),
        ):
            paths.extend(_line_plot(variant_rows, key, f"{variant.scheme_name}: {title}", ylabel, directory / _slug(key), reference))
        paths.extend(_pareto(variant_rows, directory / "security_utility_pareto", title_prefix=f"{variant.scheme_name}: "))
    return paths


def _line_plot(rows: Sequence[dict[str, Any]], key: str, title: str, ylabel: str, path_base: Path, reference: float | None) -> list[Path]:
    fig, ax = plt.subplots(figsize=(7.8, 5.2), dpi=300)
    rendered = False
    for variant in VARIANTS.values():
        points = sorted((row for row in rows if row.get("scheme_name") == variant.scheme_name), key=lambda row: float(row["utility_scale"]))
        x, y, std = _series(points, key)
        if not len(x):
            continue
        rendered = True
        ax.errorbar(x, y, yerr=std, color=variant.color, marker=variant.marker, linewidth=1.8, capsize=3, label=variant.scheme_name)
    if not rendered:
        plt.close(fig); return []
    if reference is not None:
        ax.axhline(reference, color="#64748b", linestyle="--", linewidth=1.2, label="Random classifier (0.5)")
    ax.set_xscale("log")
    ax.set_xlabel("utility_scale (log scale)"); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.32); ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return _save(fig, path_base)


def _pareto(rows: Sequence[dict[str, Any]], path_base: Path, title_prefix: str = "") -> list[Path]:
    metrics = (("linkage_top1_recovery_rate", "Linkage Top-1 recovery"), ("attribute_roc_auc", "Attribute ROC-AUC"), ("membership_roc_auc", "Membership ROC-AUC"), ("sensitive_target_recall_at_5", "Sensitive target Recall@5"))
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2), dpi=300, sharex=True)
    for axis, (metric, label) in zip(axes.flat, metrics):
        for variant in VARIANTS.values():
            points = [row for row in rows if row.get("scheme_name") == variant.scheme_name]
            x, y, _ = _series(points, metric, x_key="recall_at_5")
            if not len(x):
                continue
            scales = [float(row["utility_scale"]) for row in sorted(points, key=lambda row: float(row["recall_at_5"])) if _number(row.get(metric))]
            axis.scatter(x, y, color=variant.color, marker=variant.marker, s=48, label=variant.scheme_name)
            for x_value, y_value, scale in zip(x, y, scales):
                axis.annotate(f"{scale:g}", (x_value, y_value), xytext=(3, 3), textcoords="offset points", fontsize=6)
        if "AUC" in label:
            axis.axhline(0.5, color="#64748b", linestyle="--", linewidth=1.0)
        axis.set_title(label); axis.set_ylabel("Attack performance (lower is better)"); axis.grid(True, linestyle="--", alpha=0.28)
    for axis in axes[-1]: axis.set_xlabel("Recall@5 (higher is better)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles: fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8)
    fig.suptitle(f"{title_prefix}Security--Utility Pareto View", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, path_base)


def _utility_latency(rows: Sequence[dict[str, Any]], path_base: Path) -> list[Path]:
    fig, ax = plt.subplots(figsize=(7.8, 5.2), dpi=300)
    rendered = False
    for variant in VARIANTS.values():
        points = [row for row in rows if row.get("scheme_name") == variant.scheme_name]
        x, y, _ = _series(points, "mean_end_to_end_query_time", x_key="recall_at_5")
        if not len(x): continue
        rendered = True; ax.scatter(x, y, color=variant.color, marker=variant.marker, s=55, label=variant.scheme_name)
    if not rendered:
        plt.close(fig); return []
    ax.set_xlabel("Recall@5 (higher is better)"); ax.set_ylabel("Mean end-to-end query time (s)"); ax.set_title("Utility--Latency Trade-off")
    ax.grid(True, linestyle="--", alpha=0.32); ax.legend(loc="best", fontsize=8); fig.tight_layout()
    return _save(fig, path_base)


def _series(rows: Sequence[dict[str, Any]], key: str, x_key: str = "utility_scale") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = [row for row in rows if _number(row.get(x_key)) and _number(row.get(key))]
    valid.sort(key=lambda row: float(row[x_key]))
    return (np.asarray([float(row[x_key]) for row in valid]), np.asarray([float(row[key]) for row in valid]), np.asarray([float(row.get(f"{key}_std", 0.0)) if _number(row.get(f"{key}_std", 0.0)) else 0.0 for row in valid]))


def _number(value: object) -> bool:
    try: return np.isfinite(float(value))
    except (TypeError, ValueError): return False


def _save(fig: plt.Figure, path_base: Path) -> list[Path]:
    path_base.parent.mkdir(parents=True, exist_ok=True)
    paths = [path_base.with_suffix(".png"), path_base.with_suffix(".pdf")]
    for path in paths: fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig); return paths


def _slug(value: str) -> str:
    return value.replace("_at_", "_").replace("mean_", "").replace("_", "_")
