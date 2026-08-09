"""Cached-database CKKS full scan using the project's existing TenSEAL formula.

The exact HE primitive is intentionally the one in external_baselines/reward:
``diff = enc_query - enc_document; encrypted_distance = diff.dot(diff)``.
Only its lifecycle is corrected: documents are encrypted once offline, while a
query is encrypted once and all encrypted scores are decrypted client-side.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from comparison_experiments.ckks_end_to_end.benchmark_types import PreparedDatabase, QueryRun
from comparison_experiments.shared.ckks_utils import create_ckks_context
from dimension_reduction import l2_normalize


@dataclass
class CachedCKKSDatabase:
    context: object
    encrypted_documents: list[object]
    document_vectors: np.ndarray
    document_cipher_bytes: list[int]


class CKKSFullScanPipeline:
    """No-HNSW encrypted full scan with offline document encryption cache."""

    scheme_name = "CKKS Encrypted Full-Scan Retrieval"
    backend_type = "ckks_cached_full_scan"

    def __init__(self, poly_modulus_degree: int, coeff_mod_bit_sizes: Sequence[int], global_scale: float):
        self.poly_modulus_degree = int(poly_modulus_degree)
        self.coeff_mod_bit_sizes = [int(value) for value in coeff_mod_bit_sizes]
        self.global_scale = float(global_scale)

    def prepare_database(self, raw_embeddings: np.ndarray) -> PreparedDatabase:
        ts = _import_tenseal()
        raw = np.asarray(raw_embeddings, dtype=np.float32)
        start = time.perf_counter()
        normalized = l2_normalize(raw).astype(np.float32)
        normalization_time = time.perf_counter() - start
        key_start = time.perf_counter()
        context = create_ckks_context(self.poly_modulus_degree, self.coeff_mod_bit_sizes, self.global_scale)
        keygen_time = time.perf_counter() - key_start
        encrypt_start = time.perf_counter()
        encrypted_documents = [ts.ckks_vector(context, vector.astype(np.float64)) for vector in normalized]
        encryption_time = time.perf_counter() - encrypt_start
        serialize_start = time.perf_counter()
        document_cipher_bytes = [len(vector.serialize()) for vector in encrypted_documents]
        serialization_time = time.perf_counter() - serialize_start
        encrypted_size = int(sum(document_cipher_bytes))
        plain_size = int(normalized.nbytes)
        return PreparedDatabase(
            scheme=self.scheme_name,
            backend_type=self.backend_type,
            vector_dim=int(normalized.shape[1]),
            document_vectors=normalized,
            reference_document_vectors=normalized,
            payload=CachedCKKSDatabase(context, encrypted_documents, normalized, document_cipher_bytes),
            offline={
                "database_normalization_time": normalization_time,
                "ckks_context_keygen_time": keygen_time,
                "ckks_document_encryption_time": encryption_time,
                "ckks_database_serialization_time": serialization_time,
                # Mutually exclusive offline components. These are the only
                # components used to calculate database_setup_time.
                "database_representation_or_normalization_time": normalization_time,
                "database_keygen_time": keygen_time,
                "database_document_encryption_or_index_build_time": encryption_time,
                "database_serialization_time": serialization_time,
                "database_protection_time": normalization_time + keygen_time + encryption_time + serialization_time,
                # Kept for schema compatibility only. Do not add this to
                # database_protection_time: encryption is already included.
                "database_index_or_encryption_time": float("nan"),
                "encrypted_database_size_kb": encrypted_size / 1024.0,
                "plaintext_database_size_kb": plain_size / 1024.0,
                "database_cipher_expansion_ratio": encrypted_size / max(1, plain_size),
                "document_ciphertext_count": len(encrypted_documents),
            },
            metadata={"poly_modulus_degree": self.poly_modulus_degree, "uses_hnsw": False, "uses_encryption": True},
        )

    def query(self, database: PreparedDatabase, raw_query: np.ndarray, top_k: int) -> QueryRun:
        ts = _import_tenseal()
        cached = database.payload
        if not isinstance(cached, CachedCKKSDatabase):
            raise TypeError("CKKS pipeline requires CachedCKKSDatabase payload")
        normalize_start = time.perf_counter()
        query = l2_normalize(np.asarray(raw_query, dtype=np.float32).reshape(1, -1))[0]
        normalization_time = time.perf_counter() - normalize_start
        encrypt_start = time.perf_counter()
        encrypted_query = ts.ckks_vector(cached.context, query.astype(np.float64))
        query_encryption_time = time.perf_counter() - encrypt_start
        query_bytes = len(encrypted_query.serialize())
        server_start = time.perf_counter()
        # Same (A-B)^2 primitive as the supplied reward baseline, but documents
        # are already encrypted and never encrypted inside this query loop.
        encrypted_scores = []
        for encrypted_document in cached.encrypted_documents:
            diff = encrypted_query - encrypted_document
            encrypted_scores.append(diff.dot(diff))
        server_time = time.perf_counter() - server_start
        serialize_start = time.perf_counter()
        score_blobs = [score.serialize() for score in encrypted_scores]
        score_serialization_time = time.perf_counter() - serialize_start
        deserialize_start = time.perf_counter()
        # This local benchmark models client receipt; blobs are intentionally
        # retained only until decryption and never persisted.
        returned_bytes = sum(len(blob) for blob in score_blobs)
        client_deserialization_time = time.perf_counter() - deserialize_start
        decrypt_start = time.perf_counter()
        scores = np.asarray([float(score.decrypt()[0]) for score in encrypted_scores], dtype=np.float64)
        decrypt_time = time.perf_counter() - decrypt_start
        sort_start = time.perf_counter()
        topk = np.argsort(scores)[: min(top_k, len(scores))].astype(np.int64)
        sort_time = time.perf_counter() - sort_start
        plain = np.sum((cached.document_vectors - query) ** 2, axis=1)
        abs_error = np.abs(scores - plain)
        rel_error = abs_error / np.maximum(np.abs(plain), 1e-12)
        stage_times = {
            "query_normalization_time": normalization_time,
            "query_protection_or_encryption_time": query_encryption_time,
            "server_retrieval_time": server_time,
            "server_score_serialization_time": score_serialization_time,
            "client_score_deserialization_time": client_deserialization_time,
            "client_decryption_time": decrypt_time,
            "client_topk_sort_time": sort_time,
        }
        return QueryRun(topk, stage_times, {
            "query_upload_size_kb": query_bytes / 1024.0,
            "result_download_size_kb": returned_bytes / 1024.0,
            "num_distance_scores_decrypted": len(scores),
            "returned_score_ciphertext_count": len(encrypted_scores),
            "document_encryptions_online": 0,
            "query_encryptions_per_query": 1,
            "he_absolute_error_mean": float(np.mean(abs_error)),
            "he_relative_error_mean": float(np.mean(rel_error)),
        })


def _import_tenseal():
    try:
        import tenseal as ts
    except ModuleNotFoundError as exc:
        raise RuntimeError("TenSEAL is required for the CKKS end-to-end benchmark.") from exc
    return ts
