"""Aggregation helpers for the independent security--utility scan."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import numpy as np


def failure_metrics(keys: Sequence[str], reason: str) -> dict[str, Any]:
    row: dict[str, Any] = {key: float("nan") for key in keys}
    row["failure_reason"] = reason
    return row


def merge_failure_reason(existing: object, addition: object) -> str:
    parts = [str(part) for part in (existing, addition) if str(part or "").strip()]
    return " | ".join(dict.fromkeys(parts))


def aggregate_repetitions(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Average numeric columns per scheme/scale while preserving audit metadata."""
    groups: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(str(row["scheme_name"]), float(row["utility_scale"]))].append(row)
    aggregated: list[dict[str, Any]] = []
    for (_, _), group in sorted(groups.items(), key=lambda item: (item[0][0], item[0][1])):
        base = dict(group[0])
        base["repetitions"] = len(group)
        for key in set().union(*(row.keys() for row in group)):
            values = [row.get(key) for row in group]
            numeric = _finite_or_nan_numbers(values)
            if numeric is None:
                continue
            base[f"{key}_mean"] = float(np.nanmean(numeric))
            base[f"{key}_std"] = float(np.nanstd(numeric, ddof=0))
            # Canonical metric value is the average; the individual rows remain
            # available in raw_repetition_results.csv for reproducibility.
            base[key] = float(np.nanmean(numeric))
        base["failure_reason"] = " | ".join(
            dict.fromkeys(str(row.get("failure_reason", "")) for row in group if str(row.get("failure_reason", "")).strip())
        )
        base["status"] = "ok" if not base["failure_reason"] else "partial"
        aggregated.append(base)
    return aggregated


def _finite_or_nan_numbers(values: Sequence[object]) -> np.ndarray | None:
    converted: list[float] = []
    for value in values:
        if isinstance(value, bool):
            return None
        try:
            converted.append(float(value))
        except (TypeError, ValueError):
            return None
    return np.asarray(converted, dtype=float)
