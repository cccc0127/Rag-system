import numpy as np

from comparison_experiments.ckks_end_to_end import ckks_pipeline
from comparison_experiments.ckks_end_to_end.metrics import summarize
from comparison_experiments.ckks_end_to_end.plotting import _scheme_style
from comparison_experiments.ckks_end_to_end.runner import _offline_setup_total


class _FakeCipher:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)

    def __sub__(self, other):
        return _FakeCipher(self.values - other.values)

    def dot(self, other):
        return _FakeCipher([float(self.values @ other.values)])

    def decrypt(self):
        return self.values.tolist()

    def serialize(self):
        return b"cipher" + bytes(str(self.values.shape), "utf-8")


class _FakeTenSEAL:
    def __init__(self):
        self.encryptions = 0

    def ckks_vector(self, context, values):
        self.encryptions += 1
        return _FakeCipher(values)


def test_cached_database_encrypts_documents_offline_and_query_once(monkeypatch):
    fake = _FakeTenSEAL()
    monkeypatch.setattr(ckks_pipeline, "_import_tenseal", lambda: fake)
    monkeypatch.setattr(ckks_pipeline, "create_ckks_context", lambda *args: object())
    pipeline = ckks_pipeline.CKKSFullScanPipeline(8192, [60, 40, 40, 60], 2**40)
    database = pipeline.prepare_database(np.eye(3, dtype=np.float32))
    assert fake.encryptions == 3
    first = pipeline.query(database, np.array([1, 0, 0], dtype=np.float32), 2)
    second = pipeline.query(database, np.array([0, 1, 0], dtype=np.float32), 2)
    assert fake.encryptions == 5  # exactly one additional query encryption per query
    assert first.metadata["document_encryptions_online"] == 0
    assert first.metadata["query_encryptions_per_query"] == 1
    assert first.metadata["num_distance_scores_decrypted"] == 3
    assert np.array_equal(first.topk_indices, np.array([0, 1]))
    assert np.array_equal(second.topk_indices, np.array([1, 0]))


def test_timing_summary_reports_required_statistics():
    values = summarize([1.0, 2.0, 3.0])
    assert values["mean"] == 2.0
    assert values["p50"] == 2.0
    assert values["p95"] > 2.0


def test_offline_setup_sums_mutually_exclusive_stages_once():
    offline = {
        "database_embedding_time": 1.0,
        "database_representation_or_normalization_time": 0.1,
        "database_keygen_time": 0.2,
        "database_document_encryption_or_index_build_time": 0.3,
        "database_serialization_time": 0.4,
        # This compatibility summary intentionally overlaps the preceding
        # fields and must never be included in the total again.
        "database_protection_time": 1.0,
        "database_index_or_encryption_time": float("nan"),
    }
    assert _offline_setup_total(offline) == 2.0


def test_scale_curve_styles_are_distinct_for_all_four_schemes():
    styles = {
        _scheme_style(name, index)
        for index, name in enumerate((
            "Our DP-RAG-NoJL",
            "Our DP-RAG-JL768",
            "Our DP-RAG-JL256",
            "CKKS Encrypted Full-Scan Retrieval",
        ))
    }
    assert len(styles) == 4
