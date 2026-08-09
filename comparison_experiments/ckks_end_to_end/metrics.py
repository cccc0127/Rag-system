"""Metrics and timing summaries for the isolated CKKS benchmark."""

from __future__ import annotations

import numpy as np


def recall_mrr_at_5(reference_topk: np.ndarray, result_topk: np.ndarray) -> tuple[float, float]:
    overlaps, reciprocal_ranks = [], []
    for reference, result in zip(reference_topk, result_topk):
        reference_ids = set(int(value) for value in reference[:5])
        result_ids = [int(value) for value in result[:5]]
        overlaps.append(len(reference_ids & set(result_ids)) / max(1, min(5, len(reference_ids))))
        target = int(reference[0])
        reciprocal_ranks.append(next((1.0 / rank for rank, value in enumerate(result_ids, 1) if value == target), 0.0))
    return float(np.mean(overlaps)), float(np.mean(reciprocal_ranks))


def summarize(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(array)),
        "std": float(np.std(array, ddof=0)),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
    }
