"""Independent cached-CKKS full-scan versus Our DP-RAG benchmark runner."""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from comparison_experiments.ckks_end_to_end.ckks_pipeline import CKKSFullScanPipeline
from comparison_experiments.ckks_end_to_end.metrics import recall_mrr_at_5, summarize
from comparison_experiments.ckks_end_to_end.our_dprag_pipeline import OurDPRAGHNSWPipeline
from comparison_experiments.ckks_end_to_end.plotting import plot_end_to_end_results, plot_scale_results
from comparison_experiments.shared.ckks_utils import DEFAULT_CKKS_COEFF_MOD_BIT_SIZES, DEFAULT_CKKS_GLOBAL_SCALE, DEFAULT_CKKS_POLY_MODULUS_DEGREE, parse_coeff_mod_bit_sizes
from comparison_experiments.shared.context import add_context_args, prepare_comparison_context
from comparison_experiments.shared.retrievers import exact_topk
from evaluator import load_embedding_model


RESULT_DIR = ROOT_DIR / "comparison_experiments" / "results"
PICTURE_DIR = ROOT_DIR / "Result_picture" / "comparison" / "ckks_end_to_end"
SCALE_PICTURE_DIR = PICTURE_DIR / "database_scale"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cached CKKS full scan versus Our DP-RAG end-to-end benchmark.")
    add_context_args(parser)
    parser.set_defaults(sample_chunks=20, num_queries=5, query_seed=2027)
    parser.add_argument("--sample-chunks-list", default="")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--timing-repetitions", type=int, default=3)
    parser.add_argument("--warmup-queries", type=int, default=1)
    parser.add_argument("--output-tag", default="")
    parser.add_argument("--our-variants", default="no_jl,jl768,jl256")
    parser.add_argument("--utility-scale", type=float, default=0.01)
    parser.add_argument("--dp-delta", type=float, default=1e-5)
    parser.add_argument("--noise-seed", type=int, default=42)
    parser.add_argument("--jl-epsilon", type=float, default=0.3)
    parser.add_argument("--jl-seed", type=int, default=42)
    parser.add_argument("--hnsw-ef-search", type=int, default=64)
    parser.add_argument("--hnsw-M", type=int, default=16)
    parser.add_argument("--hnsw-ef-construction", type=int, default=200)
    parser.add_argument("--hnsw-seed", type=int, default=42)
    parser.add_argument("--enable-ckks", action="store_true", default=True)
    parser.add_argument("--disable-ckks", action="store_true")
    parser.add_argument("--ckks-poly-modulus-degree", type=int, default=DEFAULT_CKKS_POLY_MODULUS_DEGREE)
    parser.add_argument("--ckks-coeff-mod-bit-sizes", default=",".join(map(str, DEFAULT_CKKS_COEFF_MOD_BIT_SIZES)))
    parser.add_argument("--ckks-global-scale", type=float, default=DEFAULT_CKKS_GLOBAL_SCALE)
    parser.add_argument("--max-ckks-chunks", type=int, default=100)
    parser.add_argument("--ckks-serialize-database", action="store_true", default=True)
    parser.add_argument("--ckks-serialize-scores", action="store_true", default=True)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def run(args: argparse.Namespace) -> None:
    sizes = _parse_sizes(args.sample_chunks, args.sample_chunks_list)
    point_rows, scale_rows = [], []
    for size in sizes:
        rows = _run_size(args, size)
        (scale_rows if len(sizes) > 1 else point_rows).extend(rows)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    PICTURE_DIR.mkdir(parents=True, exist_ok=True)
    if point_rows:
        _save(point_rows, RESULT_DIR / "ckks_end_to_end_results.csv")
        plot_end_to_end_results(point_rows, PICTURE_DIR)
    if scale_rows:
        _save(scale_rows, RESULT_DIR / "ckks_end_to_end_scale_results.csv")
        SCALE_PICTURE_DIR.mkdir(parents=True, exist_ok=True)
        plot_scale_results(scale_rows, SCALE_PICTURE_DIR)
    _print_rows(point_rows or scale_rows)


def _run_size(args: argparse.Namespace, size: int) -> list[dict[str, Any]]:
    local_args = argparse.Namespace(**vars(args))
    local_args.sample_chunks = int(size)
    context = prepare_comparison_context(local_args)
    # Re-encode only for measured common embedding cost; model load/import time
    # remains excluded from all schemes as required by the protocol.
    model = load_embedding_model(str(args.embedding_model))
    doc_embed_start = time.perf_counter()
    raw_documents = np.asarray(model.encode([str(item["content"]) for item in context.chunk_records], batch_size=16, show_progress_bar=False), dtype=np.float32)
    database_embedding_time = time.perf_counter() - doc_embed_start
    reference = exact_topk(raw_documents, context.query_embeddings, max(5, args.top_k))
    pipelines = _build_pipelines(args, len(raw_documents))
    rows = []
    for pipeline in pipelines:
        if isinstance(pipeline, CKKSFullScanPipeline) and (args.disable_ckks or len(raw_documents) > args.max_ckks_chunks):
            rows.append(_skipped_ckks_row(pipeline, len(raw_documents), args))
            continue
        database = pipeline.prepare_database(raw_documents, context.chunk_records) if isinstance(pipeline, OurDPRAGHNSWPipeline) else pipeline.prepare_database(raw_documents)
        database.offline["database_embedding_time"] = database_embedding_time
        database.offline["database_setup_time"] = _offline_setup_total(database.offline)
        for query in context.query_embeddings[: max(0, args.warmup_queries)]:
            pipeline.query(database, query, args.top_k)
        query_runs, embedding_times = [], []
        for _ in range(args.timing_repetitions):
            for query_text in context.queries:
                embed_start = time.perf_counter()
                query_vector = np.asarray(model.encode([query_text], batch_size=1, show_progress_bar=False), dtype=np.float32)[0]
                embedding_times.append(time.perf_counter() - embed_start)
                query_runs.append(pipeline.query(database, query_vector, args.top_k))
        result_topk = np.vstack([item.topk_indices for item in query_runs[: len(context.queries)]])
        recall, mrr = recall_mrr_at_5(reference, result_topk)
        rows.append(_aggregate(database, query_runs, embedding_times, recall, mrr, size, args))
    return rows


def _build_pipelines(args: argparse.Namespace, sample_size: int) -> list[object]:
    variants = {"no_jl": ("no_jl", 256, "Our DP-RAG-NoJL"), "jl768": ("jl", 768, "Our DP-RAG-JL768"), "jl256": ("jl", 256, "Our DP-RAG-JL256")}
    result: list[object] = []
    for variant in [item.strip() for item in args.our_variants.split(",") if item.strip()]:
        if variant not in variants:
            raise ValueError(f"Unsupported --our-variants item: {variant}")
        mode, dim, name = variants[variant]
        result.append(OurDPRAGHNSWPipeline(name, mode, dim, args.jl_epsilon, args.jl_seed, args.dp_delta, args.utility_scale, args.noise_seed, args.hnsw_ef_search, args.hnsw_M, args.hnsw_ef_construction, args.hnsw_seed))
    if args.enable_ckks and not args.disable_ckks:
        result.append(CKKSFullScanPipeline(args.ckks_poly_modulus_degree, parse_coeff_mod_bit_sizes(args.ckks_coeff_mod_bit_sizes), args.ckks_global_scale))
    return result


def _aggregate(database, runs, embedding_times, recall, mrr, size, args):
    stages = {name: [run.stage_times[name] for run in runs] for name in runs[0].stage_times}
    means = {name: float(np.mean(values)) for name, values in stages.items()}
    retrieval_only = [sum(run.stage_times.values()) for run in runs]
    full = [value + embedding for value, embedding in zip(retrieval_only, embedding_times)]
    first_meta = runs[0].metadata
    row = {"scheme": database.scheme, "backend_type": database.backend_type, "status": "completed", "sample_chunks": size, "num_queries": len(runs) // args.timing_repetitions, "vector_dim": database.vector_dim, "top_k": args.top_k, "timing_repetitions": args.timing_repetitions, "hnsw_recall_at_5": recall, "hnsw_mrr_at_5": mrr, **database.offline, **means}
    row.update({"query_embedding_time_mean": float(np.mean(embedding_times)), "retrieval_only_query_time_mean": float(np.mean(retrieval_only)), "full_query_time_including_embedding_mean": float(np.mean(full)), **{f"full_query_time_{key}": value for key, value in summarize(full).items()}})
    for key in first_meta:
        row[key] = float(np.mean([float(run.metadata[key]) for run in runs]))
    row.update(database.metadata)
    return row


def _offline_setup_total(offline: dict[str, float | int]) -> float:
    """Sum each non-overlapping offline stage exactly once."""
    component_keys = (
        "database_embedding_time",
        "database_representation_or_normalization_time",
        "database_keygen_time",
        "database_document_encryption_or_index_build_time",
        "database_serialization_time",
    )
    missing = [key for key in component_keys if key not in offline]
    if missing:
        raise ValueError(f"Missing mutually exclusive offline timing fields: {missing}")
    return float(sum(float(offline[key]) for key in component_keys))


def _skipped_ckks_row(pipeline, size, args):
    return {"scheme": pipeline.scheme_name, "backend_type": pipeline.backend_type, "status": "skipped_ckks_scale_limit", "sample_chunks": size, "num_queries": args.num_queries, "vector_dim": float("nan"), "top_k": args.top_k, "timing_repetitions": args.timing_repetitions, "database_setup_time": float("nan"), "full_query_time_including_embedding_mean": float("nan"), "hnsw_recall_at_5": float("nan"), "hnsw_mrr_at_5": float("nan")}


def _parse_sizes(default, raw):
    return [int(item.strip()) for item in raw.split(",") if item.strip()] if raw else [int(default)]


def _save(rows, path):
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def _print_rows(rows):
    for row in rows:
        print(f"{row['scheme']}: {row['status']}, full query mean={row.get('full_query_time_including_embedding_mean', float('nan')):.6f}s")


if __name__ == "__main__":
    run(parse_args())
