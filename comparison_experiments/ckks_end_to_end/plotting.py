"""Figures isolated from the legacy comparison plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np


# Fixed scheme styles make every database-scale curve distinguishable both in
# colour and in monochrome/print-friendly marker shape.
_SCHEME_STYLES = {
    "Our DP-RAG-NoJL": ("#1f77b4", "^"),       # triangle
    "Our DP-RAG-JL768": ("#ff7f0e", "s"),      # square
    "Our DP-RAG-JL256": ("#2ca02c", "D"),      # diamond
    "CKKS Encrypted Full-Scan Retrieval": ("#d62728", "*"),  # star
}
_FALLBACK_COLOURS = ("#9467bd", "#8c564b", "#e377c2", "#7f7f7f")
_FALLBACK_MARKERS = ("P", "X", "v", "h")


def plot_end_to_end_results(rows: Sequence[dict[str, Any]], output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    valid = [row for row in rows if row.get("status") == "completed"]
    return [
        _bar(valid, "hnsw_recall_at_5", "Recall@5", output_dir / "ckks_e2e_recall_at_5.png"),
        _bar(valid, "hnsw_mrr_at_5", "MRR@5", output_dir / "ckks_e2e_mrr_at_5.png"),
        _stacked(valid, output_dir / "ckks_e2e_offline_setup_breakdown.png"),
        _stacked(valid, output_dir / "ckks_e2e_online_latency_breakdown.png", online=True),
        _bar(valid, "full_query_time_including_embedding_mean", "Full End-to-End Query Latency", output_dir / "ckks_e2e_end_to_end_query_latency.png", log=True),
        _bar(valid, "server_retrieval_time", "Server Retrieval Time", output_dir / "ckks_e2e_server_retrieval_time.png", log=True),
        _communication(valid, output_dir / "ckks_e2e_communication.png"),
        _bar(valid, "he_absolute_error_mean", "CKKS Mean Absolute Distance Error", output_dir / "ckks_e2e_he_error.png", log=True),
    ]


def plot_scale_results(rows: Sequence[dict[str, Any]], output_dir: Path) -> list[Path]:
    valid = [row for row in rows if row.get("status") == "completed"]
    output_dir.mkdir(parents=True, exist_ok=True)
    return [
        _line(valid, "full_query_time_including_embedding_mean", "End-to-End Query Latency vs Database Size", output_dir / "ckks_e2e_scale_query_latency.png", log=True),
        _line(valid, "database_setup_time", "Offline Setup Time vs Database Size", output_dir / "ckks_e2e_scale_setup_time.png", log=True),
        _line(valid, "hnsw_recall_at_5", "Recall@5 vs Database Size", output_dir / "ckks_e2e_scale_recall_at_5.png"),
        _line(valid, "hnsw_mrr_at_5", "MRR@5 vs Database Size", output_dir / "ckks_e2e_scale_mrr_at_5.png"),
    ]


def _bar(rows, key, title, path, log=False):
    labels, values = [str(row["scheme"]) for row in rows], [float(row.get(key, np.nan)) for row in rows]
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=160)
    ax.bar(labels, values, color="#0f766e")
    ax.set_title(title); ax.set_ylabel(key); ax.grid(True, axis="y", linestyle="--", alpha=.35)
    if log: ax.set_yscale("log")
    fig.autofmt_xdate(rotation=23, ha="right"); fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)
    return path


def _stacked(rows, path, online=False):
    keys = (
        ["query_protection_or_encryption_time", "server_retrieval_time", "client_decryption_time", "client_topk_sort_time"]
        if online
        else [
            "database_embedding_time",
            "database_representation_or_normalization_time",
            "database_keygen_time",
            "database_document_encryption_or_index_build_time",
            "database_serialization_time",
        ]
    )
    fig, ax = plt.subplots(figsize=(11, 5.4), dpi=160); bottom = np.zeros(len(rows)); labels = [str(row["scheme"]) for row in rows]
    for key in keys:
        values = np.array([float(row.get(key, 0.0)) for row in rows]); ax.bar(labels, values, bottom=bottom, label=key); bottom += values
    ax.set_title("Online Latency Breakdown" if online else "Offline Database Setup Breakdown"); ax.set_ylabel("Seconds"); ax.legend(fontsize=8); ax.grid(True, axis="y", linestyle="--", alpha=.35)
    fig.autofmt_xdate(rotation=23, ha="right"); fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)
    return path


def _communication(rows, path):
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=160); labels = [str(row["scheme"]) for row in rows]; upload = [float(row.get("query_upload_size_kb", 0.0)) for row in rows]; download = [float(row.get("result_download_size_kb", 0.0)) for row in rows]
    ax.bar(labels, upload, label="query upload"); ax.bar(labels, download, bottom=upload, label="result download"); ax.set_title("Measured Serialized Communication Size"); ax.set_ylabel("KB (not network latency)"); ax.legend(); fig.autofmt_xdate(rotation=23, ha="right"); fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig); return path


def _line(rows, key, title, path, log=False):
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=160)
    for ordinal, scheme in enumerate(dict.fromkeys(str(row["scheme"]) for row in rows)):
        subset = sorted((row for row in rows if row["scheme"] == scheme), key=lambda row: int(row["sample_chunks"]))
        colour, marker = _scheme_style(scheme, ordinal)
        ax.plot(
            [int(row["sample_chunks"]) for row in subset],
            [float(row.get(key, np.nan)) for row in subset],
            color=colour,
            marker=marker,
            markersize=8,
            markeredgecolor="#202020",
            markeredgewidth=0.55,
            linewidth=2.1,
            label=scheme,
        )
    ax.set_title(title); ax.set_xlabel("Chunks"); ax.set_ylabel(key); ax.grid(True, linestyle="--", alpha=.35); ax.legend(fontsize=8)
    if log: ax.set_yscale("log")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig); return path


def _scheme_style(scheme: str, ordinal: int) -> tuple[str, str]:
    """Return a deterministic colour/marker pair for a scheme curve."""
    return _SCHEME_STYLES.get(
        str(scheme),
        (_FALLBACK_COLOURS[ordinal % len(_FALLBACK_COLOURS)], _FALLBACK_MARKERS[ordinal % len(_FALLBACK_MARKERS)]),
    )
