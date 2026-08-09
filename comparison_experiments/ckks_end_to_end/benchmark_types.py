"""Data structures for the isolated end-to-end benchmark.

The name deliberately avoids ``types.py``, which would shadow Python's
standard-library :mod:`types` module when ``runner.py`` is executed directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class PreparedDatabase:
    scheme: str
    backend_type: str
    vector_dim: int
    document_vectors: np.ndarray
    reference_document_vectors: np.ndarray
    payload: Any
    offline: dict[str, float | int]
    metadata: dict[str, float | int | str | bool] = field(default_factory=dict)


@dataclass
class QueryRun:
    topk_indices: np.ndarray
    stage_times: dict[str, float]
    metadata: dict[str, float | int] = field(default_factory=dict)
