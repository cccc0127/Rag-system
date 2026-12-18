"""Source-document-disjoint database/query preparation for the scan.

The ordinary retrieval queries are derived once from held-out source documents.
Their text and embeddings are then reused verbatim by every scheme and scale.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from evaluator import generate_random_queries, sample_chunks


@dataclass(frozen=True)
class FixedQueryContext:
    documents: list[dict[str, str]]
    database_documents: list[dict[str, str]]
    query_documents: list[dict[str, str]]
    chunk_records: list[dict[str, object]]
    raw_embeddings: np.ndarray
    queries: list[str]
    query_embeddings: np.ndarray
    metadata: dict[str, Any]


def build_fixed_query_context(
    documents: Sequence[dict[str, str]],
    model: object,
    *,
    sample_chunks: int,
    chunk_size: int,
    overlap: int,
    enable_nlp_privacy: bool,
    query_split_seed: int,
    query_source_fraction: float,
    num_queries: int,
    query_max_chars: int,
    embedding_model: str,
) -> FixedQueryContext:
    """Split documents before chunking and encode ordinary queries exactly once."""
    if not 0.0 < query_source_fraction < 1.0:
        raise ValueError("--query-source-fraction must be in (0, 1)")
    source_docs = [dict(document) for document in documents]
    _validate_sources(source_docs)
    if len(source_docs) < 2:
        raise RuntimeError("At least two source documents are required for a source-disjoint query split")

    rng = np.random.default_rng(query_split_seed)
    order = rng.permutation(len(source_docs))
    query_count = max(1, min(len(source_docs) - 1, int(round(len(source_docs) * query_source_fraction))))
    query_ids = set(int(index) for index in order[:query_count])
    query_documents = [source_docs[index] for index in range(len(source_docs)) if index in query_ids]
    database_documents = [source_docs[index] for index in range(len(source_docs)) if index not in query_ids]

    # Randomised source order prevents the old lexical-order streaming cap from
    # always selecting the first few Enron emails, while retaining reproducibility.
    database_order = rng.permutation(len(database_documents))
    ordered_database = [database_documents[int(index)] for index in database_order]
    database_chunks = _chunk_documents(
        ordered_database, sample_chunks, chunk_size, overlap, enable_nlp_privacy
    )
    if not database_chunks:
        raise RuntimeError("The database source-document split produced no chunks")
    query_chunks = _chunk_documents(
        query_documents, max(num_queries * 2, num_queries), chunk_size, overlap, enable_nlp_privacy
    )
    if not query_chunks:
        raise RuntimeError("The query source-document split produced no chunks")

    queries = [_truncate_query(query, query_max_chars) for query in generate_random_queries(query_chunks, num_queries, query_split_seed)]
    texts = [str(record["content"]) for record in database_chunks]
    raw_embeddings = np.asarray(model.encode(texts, batch_size=16, show_progress_bar=True), dtype=np.float32)
    query_embeddings = np.asarray(
        model.encode(queries, batch_size=max(1, len(queries)), show_progress_bar=False), dtype=np.float32
    )
    database_sources = sorted({str(record["filename"]) for record in database_chunks})
    query_sources = sorted(str(document["filename"]) for document in query_documents)
    overlap_sources = set(database_sources) & set(query_sources)
    if overlap_sources:
        raise RuntimeError("Database and ordinary-query source documents overlap")
    metadata: dict[str, Any] = {
        "query_protocol": "source_document_disjoint_filename",
        "source_identifier_field": "filename",
        "query_split_seed": int(query_split_seed),
        "query_source_fraction": float(query_source_fraction),
        "database_source_document_count": len(database_documents),
        "query_source_document_count": len(query_documents),
        "database_chunk_count": len(database_chunks),
        "query_count": len(queries),
        "database_source_ids_sha256": _stable_hash(database_sources),
        "query_source_ids_sha256": _stable_hash(query_sources),
        "query_texts_sha256": _stable_hash(queries),
        "embedding_model": str(embedding_model),
        "query_embedding_dim": int(query_embeddings.shape[1]),
    }
    return FixedQueryContext(source_docs, database_documents, query_documents, database_chunks, raw_embeddings, queries, query_embeddings, metadata)


def _chunk_documents(documents: Sequence[dict[str, str]], limit: int, chunk_size: int, overlap: int, enable_nlp_privacy: bool) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for document in documents:
        remaining = limit - len(records)
        if remaining <= 0:
            break
        records.extend(sample_chunks(iter((document,)), remaining, chunk_size, overlap, enable_nlp_privacy))
    return records


def _truncate_query(query: str, max_chars: int) -> str:
    text = str(query).strip()
    if max_chars <= 0:
        return text
    return text[:max_chars].strip() or "general document topic"


def _validate_sources(documents: Sequence[dict[str, str]]) -> None:
    names = [str(document.get("filename", "")) for document in documents]
    if not all(names) or len(names) != len(set(names)):
        raise ValueError("Source-document splitting requires unique non-empty 'filename' values")


def _stable_hash(values: Sequence[str]) -> str:
    joined = "\n".join(sorted(str(value) for value in values)).encode("utf-8")
    return hashlib.sha256(joined).hexdigest()
