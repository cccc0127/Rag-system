"""Lifecycle-separated Our DP-RAG + HNSW pipeline for the isolated benchmark."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np

from comparison_experiments.ckks_end_to_end.benchmark_types import PreparedDatabase, QueryRun
from dimension_reduction import l2_normalize
from gaussian_noise import AnalyticGaussianCalibrator
from hnsw_experiments.hnsw_index import HNSWRetriever
from representation_layer import RepresentationConfig, build_representation, transform_query_representation


@dataclass
class OurDPRAGCachedIndex:
    representation_state: object
    retriever: object


class OurDPRAGHNSWPipeline:
    backend_type = "our_dprag_hnsw"

    def __init__(self, name: str, representation_mode: str, jl_target_dim: int, jl_epsilon: float, jl_seed: int, dp_delta: float, utility_scale: float, noise_seed: int, ef_search: int, M: int, ef_construction: int, hnsw_seed: int):
        self.name, self.representation_mode, self.jl_target_dim = name, representation_mode, int(jl_target_dim)
        self.jl_epsilon, self.jl_seed = float(jl_epsilon), int(jl_seed)
        self.dp_delta, self.utility_scale, self.noise_seed = float(dp_delta), float(utility_scale), int(noise_seed)
        self.ef_search, self.M, self.ef_construction, self.hnsw_seed = int(ef_search), int(M), int(ef_construction), int(hnsw_seed)

    def prepare_database(self, raw_embeddings: np.ndarray, records: Sequence[Dict[str, object]]) -> PreparedDatabase:
        protection_start = time.perf_counter()
        representation = build_representation(np.asarray(raw_embeddings, dtype=np.float32), config=RepresentationConfig(mode=self.representation_mode, jl_target_dim=self.jl_target_dim, jl_epsilon=self.jl_epsilon, jl_random_seed=self.jl_seed))
        calibrator = AnalyticGaussianCalibrator(delta=self.dp_delta, utility_scale=self.utility_scale, random_state=self.noise_seed)
        applications = [calibrator.apply_noise_with_diagnostics(vector, float(record["raw_sensitivity_score"])) for vector, record in zip(representation.document_vectors, records)]
        protected = l2_normalize(np.vstack([item.noised_vector for item in applications])).astype(np.float32)
        protection_time = time.perf_counter() - protection_start
        build_start = time.perf_counter()
        retriever = HNSWRetriever(dim=protected.shape[1], space="cosine", M=self.M, ef_construction=self.ef_construction, ef_search=self.ef_search, random_seed=self.hnsw_seed).build(protected)
        index_time = time.perf_counter() - build_start
        return PreparedDatabase(self.name, self.backend_type, int(protected.shape[1]), protected, l2_normalize(raw_embeddings), OurDPRAGCachedIndex(representation.state, retriever), {
            "database_protection_time": protection_time,
            "database_index_or_encryption_time": index_time,
            "database_representation_or_normalization_time": protection_time,
            "database_keygen_time": 0.0,
            "database_document_encryption_or_index_build_time": index_time,
            "database_serialization_time": 0.0,
            "database_index_build_time": index_time,
            "encrypted_database_size_kb": float("nan"),
            "plaintext_database_size_kb": float(protected.nbytes / 1024.0),
            "database_cipher_expansion_ratio": float("nan"),
            "document_ciphertext_count": 0,
        }, {"uses_hnsw": True, "uses_encryption": False, "utility_scale": self.utility_scale})

    def query(self, database: PreparedDatabase, raw_query: np.ndarray, top_k: int) -> QueryRun:
        cached = database.payload
        if not isinstance(cached, OurDPRAGCachedIndex):
            raise TypeError("Our DP-RAG pipeline requires OurDPRAGCachedIndex payload")
        protect_start = time.perf_counter()
        protected_query = l2_normalize(transform_query_representation(np.asarray(raw_query, dtype=np.float32).reshape(1, -1), cached.representation_state))[0]
        protect_time = time.perf_counter() - protect_start
        search_start = time.perf_counter()
        topk, _ = cached.retriever.search(protected_query, top_k=top_k)
        search_time = time.perf_counter() - search_start
        return QueryRun(np.asarray(topk, dtype=np.int64), {
            "query_normalization_time": 0.0,
            "query_protection_or_encryption_time": protect_time,
            "server_retrieval_time": search_time,
            "server_score_serialization_time": 0.0,
            "client_score_deserialization_time": 0.0,
            "client_decryption_time": 0.0,
            "client_topk_sort_time": 0.0,
        }, {"query_upload_size_kb": float(protected_query.nbytes / 1024.0), "result_download_size_kb": float(top_k * np.dtype(np.int64).itemsize / 1024.0), "num_distance_scores_decrypted": 0, "returned_score_ciphertext_count": 0, "document_encryptions_online": 0, "query_encryptions_per_query": 0, "he_absolute_error_mean": float("nan"), "he_relative_error_mean": float("nan")})
