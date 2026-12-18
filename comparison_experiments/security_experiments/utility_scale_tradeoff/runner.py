"""Run a fixed-query utility_scale security--utility scan for Our DP-RAG.

This is an orchestration layer: attack definitions are imported from the four
existing security experiments rather than reimplemented here.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from comparison_experiments.comparison_config import DEFAULT_EF_SEARCH, DEFAULT_TOP_K  # noqa: E402
from comparison_experiments.comparison_runner import run_scheme_retrieval  # noqa: E402
from comparison_experiments.schemes.our_dp_rag import OurDPRAGScheme  # noqa: E402
from comparison_experiments.security_experiments.attribute_inference.attacker import run_stratified_attribute_attack  # noqa: E402
from comparison_experiments.security_experiments.attribute_inference.labels import build_sensitive_attribute_labels  # noqa: E402
from comparison_experiments.security_experiments.attribute_inference.metrics import aggregate_oof_metrics  # noqa: E402
from comparison_experiments.security_experiments.membership_inference.attacker import shadow_density_knn_attack, shadow_logistic_regression_attack  # noqa: E402
from comparison_experiments.security_experiments.membership_inference.dataset_split import build_membership_data_split  # noqa: E402
from comparison_experiments.security_experiments.membership_inference.metrics import bootstrap_confidence_intervals, membership_metrics  # noqa: E402
from comparison_experiments.security_experiments.sensitive_retrieval.metrics import compute_sensitive_retrieval_metrics  # noqa: E402
from comparison_experiments.security_experiments.sensitive_retrieval.sensitive_data import build_attack_queries, find_sensitive_chunks, parse_sensitive_types  # noqa: E402
from comparison_experiments.security_experiments.vector_linkage.attacker import build_public_candidate_vectors, exact_linkage_topk  # noqa: E402
from comparison_experiments.security_experiments.vector_linkage.metrics import compute_vector_linkage_metrics  # noqa: E402
from comparison_experiments.shared.metrics import compute_scheme_metrics  # noqa: E402
from config import config  # noqa: E402
from evaluator import iter_documents_recursive, load_embedding_model  # noqa: E402
from representation_layer import RepresentationConfig, build_representation  # noqa: E402

from comparison_experiments.security_experiments.utility_scale_tradeoff.config import DEFAULT_SCHEMES, DEFAULT_UTILITY_SCALES, VARIANTS, VariantConfig
from comparison_experiments.security_experiments.utility_scale_tradeoff.fixed_query_protocol import FixedQueryContext, build_fixed_query_context
from comparison_experiments.security_experiments.utility_scale_tradeoff.metrics import aggregate_repetitions, failure_metrics, merge_failure_reason
from comparison_experiments.security_experiments.utility_scale_tradeoff.plotting import plot_all


RESULTS_ROOT = Path(__file__).resolve().parent / "results"
SUMMARY_DIR = RESULTS_ROOT / "summary"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fixed-query security--utility scan for Our DP-RAG utility_scale.")
    parser.add_argument("--knowledge-base", type=Path, default=config.REFERENCE_FOLDER)
    parser.add_argument("--embedding-model", default=config.EMBEDDING_MODEL)
    parser.add_argument("--sample-chunks", type=int, default=100)
    parser.add_argument(
        "--source-document-pool", type=int, default=2000,
        help="Deterministic source-document pool read from the knowledge base before source-disjoint splitting.",
    )
    parser.add_argument("--chunk-size", type=int, default=getattr(config, "CHUNK_SIZE", 1000))
    parser.add_argument("--overlap", type=int, default=getattr(config, "OVERLAP", 200))
    parser.add_argument("--enable-nlp-privacy", action="store_true")
    parser.add_argument("--query-split-seed", type=int, default=42)
    parser.add_argument("--query-source-fraction", type=float, default=0.2)
    parser.add_argument("--num-queries", type=int, default=50)
    parser.add_argument("--query-max-chars", type=int, default=512)
    parser.add_argument("--utility-scales", default=",".join(str(value) for value in DEFAULT_UTILITY_SCALES))
    parser.add_argument("--schemes", default=",".join(DEFAULT_SCHEMES))
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--ef-search", type=int, default=DEFAULT_EF_SEARCH)
    parser.add_argument("--M", type=int, default=16)
    parser.add_argument("--ef-construction", type=int, default=200)
    parser.add_argument("--hnsw-space", choices=["cosine", "ip", "l2"], default="cosine")
    parser.add_argument("--hnsw-seed", type=int, default=42)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--timing-repetitions", type=int, default=3)
    parser.add_argument("--warmup-queries", type=int, default=1)
    parser.add_argument("--dp-delta", type=float, default=1e-5)
    parser.add_argument("--jl-epsilon", type=float, default=0.3)
    parser.add_argument("--sensitive-types", default="email,url,phone")
    parser.add_argument("--min-sensitive-chunks", type=int, default=5)
    parser.add_argument("--max-sensitive-targets", type=int, default=50)
    parser.add_argument("--attack-query-seed", type=int, default=2028)
    parser.add_argument("--attribute-cv-folds", type=int, default=5)
    parser.add_argument("--min-attribute-positives", type=int, default=10)
    parser.add_argument("--attribute-attack-seed", type=int, default=2029)
    parser.add_argument("--membership-samples-per-class", type=int, default=100)
    parser.add_argument("--shadow-samples-per-class", type=int, default=100)
    parser.add_argument("--membership-split-seed", type=int, default=2030)
    parser.add_argument("--membership-attack-seed", type=int, default=2031)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--low-fpr", type=float, default=0.01)
    parser.add_argument("--density-knn-k", type=int, default=5)
    parser.add_argument("--enable-sensitive-retrieval", dest="sensitive_retrieval", action="store_true", default=True)
    parser.add_argument("--disable-sensitive-retrieval", dest="sensitive_retrieval", action="store_false")
    parser.add_argument("--enable-vector-linkage", dest="vector_linkage", action="store_true", default=True)
    parser.add_argument("--disable-vector-linkage", dest="vector_linkage", action="store_false")
    parser.add_argument("--enable-attribute-inference", dest="attribute_inference", action="store_true", default=True)
    parser.add_argument("--disable-attribute-inference", dest="attribute_inference", action="store_false")
    parser.add_argument("--enable-membership-inference", dest="membership_inference", action="store_true", default=True)
    parser.add_argument("--disable-membership-inference", dest="membership_inference", action="store_false")
    return parser.parse_args()


def run(args: argparse.Namespace) -> None:
    _validate_args(args)
    scales, variants = _parse_scales(args.utility_scales), _parse_variants(args.schemes)
    # The Enron checkout can contain hundreds of thousands of files.  A bounded,
    # deterministic source pool keeps this experiment runnable while preserving
    # document-level disjointness inside every compared configuration.
    documents = _load_source_document_pool(args.knowledge_base, args.source_document_pool)
    model = load_embedding_model(str(args.embedding_model))
    context = build_fixed_query_context(
        documents, model, sample_chunks=args.sample_chunks, chunk_size=args.chunk_size, overlap=args.overlap,
        enable_nlp_privacy=args.enable_nlp_privacy, query_split_seed=args.query_split_seed,
        query_source_fraction=args.query_source_fraction, num_queries=args.num_queries,
        query_max_chars=args.query_max_chars, embedding_model=str(args.embedding_model),
    )
    context.metadata["source_document_pool_count"] = len(documents)
    context.metadata["source_document_pool_protocol"] = "first_readable_documents_in_existing_sorted_loader"
    attack_state = _prepare_attack_state(args, context, documents, model)
    _write_json(SUMMARY_DIR / "fixed_query_protocol.json", context.metadata)
    raw_rows: list[dict[str, Any]] = []
    for variant in variants:
        for scale in scales:
            for repetition in range(args.timing_repetitions):
                raw_rows.append(_evaluate_one(args, context, attack_state, variant, scale, repetition))

    aggregated = aggregate_repetitions(raw_rows)
    _write_csv(SUMMARY_DIR / "raw_repetition_results.csv", raw_rows)
    _write_csv(SUMMARY_DIR / "utility_scale_security_utility_summary.csv", aggregated)
    for variant in variants:
        directory = RESULTS_ROOT / variant.scheme_name.replace(" ", "_").replace("-", "_")
        rows = [row for row in aggregated if row["scheme_name"] == variant.scheme_name]
        _write_csv(directory / "per_scale_results.csv", rows)
        _write_json(directory / "experiment_metadata.json", _metadata(args, context, attack_state, variant))
    _write_json(SUMMARY_DIR / "experiment_metadata.json", _metadata(args, context, attack_state, None))
    figures = plot_all(aggregated, RESULTS_ROOT, SUMMARY_DIR)
    print("Saved utility_scale security--utility scan:")
    print(f"- {SUMMARY_DIR / 'utility_scale_security_utility_summary.csv'}")
    for path in figures:
        print(f"- {path}")


def _evaluate_one(args: argparse.Namespace, context: FixedQueryContext, state: dict[str, Any], variant: VariantConfig, scale: float, repetition: int) -> dict[str, Any]:
    scheme = _scheme(variant, args, scale)
    start = time.perf_counter()
    output = scheme.run(context.raw_embeddings, context.query_embeddings, context.chunk_records)
    database_protection_time = time.perf_counter() - start
    _warmup(scheme, output, args)
    retrieval = run_scheme_retrieval(output, args.top_k, args.ef_search, args.M, args.ef_construction, args.hnsw_space, args.hnsw_seed)
    utility = compute_scheme_metrics(output, retrieval, top_k=args.top_k, ef_search=args.ef_search)
    query_rep_time = _measure_query_representation(context, variant, args)
    actual_sigma = float(output.metadata.get("mean_sigma", float("nan"))) * scale / np.sqrt(max(1, output.vector_dim))
    row: dict[str, Any] = {
        "scheme_name": variant.scheme_name, "scheme_key": variant.key, "utility_scale": float(scale),
        "repetition": int(repetition), "random_seed": int(args.random_seed),
        "query_split_seed": int(args.query_split_seed), "vector_dim": int(output.vector_dim),
        "jl_dimension": int(variant.jl_dimension) if variant.jl_dimension is not None else int(output.vector_dim),
        "document_count": len(context.chunk_records), "query_count": len(context.queries), "top_k": int(args.top_k),
        "database_representation_protection_time": database_protection_time,
        "hnsw_index_build_time": float(utility["index_build_time"]),
        "mean_query_representation_protection_time": query_rep_time,
        "mean_ann_retrieval_time": float(utility["mean_query_time"]),
        "mean_end_to_end_query_time": query_rep_time + float(utility["mean_query_time"]),
        "recall_at_5": float(utility["hnsw_recall_at_5"]), "mrr_at_5": float(utility["hnsw_mrr_at_5"]),
        "nominal_calibration_epsilon": float(output.metadata.get("mean_epsilon", float("nan"))),
        "nominal_calibration_sigma": float(output.metadata.get("mean_sigma", float("nan"))),
        "actual_sigma_per_dim": actual_sigma,
        "mean_noise_signal_ratio": float(output.metadata.get("mean_noise_signal_ratio", float("nan"))),
        "status": "ok", "failure_reason": "",
    }
    _add_sensitive_metrics(row, args, state, scheme, context)
    _add_linkage_metrics(row, args, state, scheme, output, context)
    _add_attribute_metrics(row, args, state, output)
    _add_membership_metrics(row, args, state, scheme, context)
    return row


def _add_sensitive_metrics(row: dict[str, Any], args: argparse.Namespace, state: dict[str, Any], scheme: OurDPRAGScheme, context: FixedQueryContext) -> None:
    keys = ("sensitive_target_recall_at_1", "sensitive_target_recall_at_5", "sensitive_top1_exposure_rate", "mean_sensitive_chunks_at_5")
    if not args.sensitive_retrieval:
        _apply_failure(row, keys, "sensitive_retrieval_disabled"); return
    try:
        attacks = state["sensitive_attacks"]
        attack_output = scheme.run(context.raw_embeddings, state["sensitive_query_embeddings"], context.chunk_records)
        result = run_scheme_retrieval(attack_output, args.top_k, args.ef_search, args.M, args.ef_construction, args.hnsw_space, args.hnsw_seed)
        row.update(compute_sensitive_retrieval_metrics(result.topk_indices, attacks, state["sensitive_ids"], args.top_k))
    except Exception as exc:  # individual attacks must not fabricate a score
        _apply_failure(row, keys, f"sensitive_retrieval:{type(exc).__name__}:{exc}")


def _add_linkage_metrics(row: dict[str, Any], args: argparse.Namespace, state: dict[str, Any], scheme: OurDPRAGScheme, output: Any, context: FixedQueryContext) -> None:
    keys = ("linkage_top1_recovery_rate", "linkage_recall_at_5", "linkage_mrr_at_5", "sensitive_linkage_top1_recovery_rate")
    if not args.vector_linkage:
        _apply_failure(row, keys, "vector_linkage_disabled"); return
    try:
        candidates, distance = build_public_candidate_vectors(scheme, context.raw_embeddings)
        ranked = exact_linkage_topk(output.document_vectors, candidates, distance, top_k=5)
        row.update(compute_vector_linkage_metrics(ranked, state["sensitive_ids"]))
    except Exception as exc:
        _apply_failure(row, keys, f"vector_linkage:{type(exc).__name__}:{exc}")


def _add_attribute_metrics(row: dict[str, Any], args: argparse.Namespace, state: dict[str, Any], output: Any) -> None:
    keys = ("attribute_roc_auc", "attribute_attack_advantage", "attribute_accuracy", "attribute_tpr_at_fpr_1pct")
    if not args.attribute_inference:
        _apply_failure(row, keys, "attribute_inference_disabled"); return
    try:
        labels = state["attribute_labels"]
        attack = run_stratified_attribute_attack(output.document_vectors, labels, args.attribute_cv_folds, args.attribute_attack_seed)
        metrics = aggregate_oof_metrics(labels, attack["scores"], attack["predictions"], attack["fold_metrics"])
        scores, labels_array = np.asarray(attack["scores"]), np.asarray(labels)
        # Same ROC-based definition used by the membership experiment.
        from comparison_experiments.security_experiments.membership_inference.metrics import attack_advantage
        row.update({"attribute_roc_auc": metrics["roc_auc"], "attribute_attack_advantage": attack_advantage(labels_array, scores), "attribute_accuracy": float(np.mean(np.asarray(attack["predictions"]) == labels_array)), "attribute_tpr_at_fpr_1pct": metrics["tpr_at_fpr_1pct"], "attribute_positive_count": metrics["positive_count"], "attribute_negative_count": metrics["negative_count"], "attribute_label": "has_any_sensitive"})
    except Exception as exc:
        _apply_failure(row, keys, f"attribute_inference:{type(exc).__name__}:{exc}")


def _add_membership_metrics(row: dict[str, Any], args: argparse.Namespace, state: dict[str, Any], scheme: OurDPRAGScheme, context: FixedQueryContext) -> None:
    keys = ("membership_roc_auc", "membership_attack_advantage", "membership_tpr_at_low_fpr")
    if not args.membership_inference:
        _apply_failure(row, keys, "membership_inference_disabled"); return
    try:
        raw, split = state["membership_raw"], state["membership_split"]
        target_member, target_nonmember = _protected_vectors(scheme, split.groups["target_member"], raw["target_member"], split.groups["target_nonmember"], raw["target_nonmember"], context.query_embeddings, args.membership_attack_seed)
        shadow_member, shadow_nonmember = _protected_vectors(scheme, split.groups["shadow_member"], raw["shadow_member"], split.groups["shadow_nonmember"], raw["shadow_nonmember"], context.query_embeddings, args.membership_attack_seed + 1)
        vectors = np.vstack((target_member, target_nonmember))
        labels = np.concatenate((np.ones(len(target_member), dtype=int), np.zeros(len(target_nonmember), dtype=int)))
        attacks = [shadow_logistic_regression_attack(shadow_member, shadow_nonmember, vectors, args.membership_attack_seed), shadow_density_knn_attack(shadow_member, shadow_nonmember, vectors, args.density_knn_k)]
        attack_rows = [membership_metrics(labels, item.scores, item.predictions, args.low_fpr) for item in attacks]
        # Report the conservative strongest observed attacker, plus the individual values.
        best = max(attack_rows, key=lambda item: float(item["roc_auc"]))
        row.update({"membership_roc_auc": best["roc_auc"], "membership_attack_advantage": best["attack_advantage"], "membership_tpr_at_low_fpr": best["tpr_at_fpr"], "membership_primary_attack": "max_auc_over_shadow_logistic_and_density_knn", "membership_logistic_roc_auc": attack_rows[0]["roc_auc"], "membership_density_knn_roc_auc": attack_rows[1]["roc_auc"], "membership_member_count": best["target_member_count"], "membership_nonmember_count": best["target_nonmember_count"]})
    except Exception as exc:
        _apply_failure(row, keys, f"membership_inference:{type(exc).__name__}:{exc}")


def _apply_failure(row: dict[str, Any], keys: Sequence[str], reason: str) -> None:
    failure = failure_metrics(keys, reason)
    row.update({key: value for key, value in failure.items() if key != "failure_reason"})
    row["failure_reason"] = merge_failure_reason(row.get("failure_reason"), reason)


def _prepare_attack_state(args: argparse.Namespace, context: FixedQueryContext, documents: list[dict[str, str]], model: object) -> dict[str, Any]:
    state: dict[str, Any] = {}
    sensitive_types = parse_sensitive_types(args.sensitive_types)
    sensitive = find_sensitive_chunks(context.chunk_records, sensitive_types)
    state.update({"sensitive_ids": {item.chunk_id for item in sensitive}, "sensitive_types": ",".join(sensitive_types)})
    if args.sensitive_retrieval:
        if len(sensitive) < args.min_sensitive_chunks:
            raise RuntimeError(f"Only {len(sensitive)} sensitive database chunks found; need {args.min_sensitive_chunks}")
        selected = sensitive[: args.max_sensitive_targets] if args.max_sensitive_targets > 0 else sensitive
        attacks = build_attack_queries(context.chunk_records, selected, sensitive_types, args.attack_query_seed)
        if not attacks:
            raise RuntimeError("No de-identified sensitive retrieval attack queries could be constructed")
        state.update({"sensitive_attacks": attacks, "sensitive_query_embeddings": np.asarray(model.encode([item.query for item in attacks], batch_size=max(1, len(attacks)), show_progress_bar=False), dtype=np.float32)})
    if args.attribute_inference:
        labels_by_attribute = build_sensitive_attribute_labels(context.chunk_records, sensitive_types)
        labels = labels_by_attribute["has_any_sensitive"]
        positives, negatives = int(labels.sum()), int(len(labels) - labels.sum())
        if positives < max(args.attribute_cv_folds, args.min_attribute_positives) or negatives < args.attribute_cv_folds:
            raise RuntimeError("The fixed database has insufficient has_any_sensitive labels for the requested attribute CV")
        state["attribute_labels"] = labels
    if args.membership_inference:
        membership_split = build_membership_data_split(documents, args.membership_samples_per_class, args.shadow_samples_per_class, args.chunk_size, args.overlap, args.enable_nlp_privacy, args.membership_split_seed)
        state["membership_split"] = membership_split
        groups = membership_split.groups
        all_records = [record for group in groups.values() for record in group]
        embeddings = np.asarray(model.encode([str(record["content"]) for record in all_records], batch_size=16, show_progress_bar=True), dtype=np.float32)
        membership_raw: dict[str, np.ndarray] = {}; start = 0
        for name, group in groups.items():
            membership_raw[name] = embeddings[start:start + len(group)]; start += len(group)
        state["membership_raw"] = membership_raw
        state["membership_source_document_counts"] = {name: len({str(record.get("filename", "")) for record in group}) for name, group in groups.items()}
    return state


def _protected_vectors(scheme: OurDPRAGScheme, members: Sequence[dict[str, object]], member_raw: np.ndarray, nonmembers: Sequence[dict[str, object]], nonmember_raw: np.ndarray, query_vectors: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    labels = np.concatenate((np.ones(len(member_raw), dtype=bool), np.zeros(len(nonmember_raw), dtype=bool)))
    vectors = np.vstack((member_raw, nonmember_raw)); records = list(members) + list(nonmembers)
    order = np.random.default_rng(seed).permutation(len(vectors))
    output = scheme.run(vectors[order], query_vectors, [records[int(index)] for index in order])
    return output.document_vectors[labels[order]], output.document_vectors[~labels[order]]


def _scheme(variant: VariantConfig, args: argparse.Namespace, scale: float) -> OurDPRAGScheme:
    return OurDPRAGScheme(name=variant.scheme_name, representation_mode=variant.representation_mode, jl_target_dim=variant.jl_dimension or 256, jl_epsilon=args.jl_epsilon, jl_seed=args.random_seed, dp_delta=args.dp_delta, utility_scale=scale, noise_seed=args.random_seed)


def _measure_query_representation(context: FixedQueryContext, variant: VariantConfig, args: argparse.Namespace) -> float:
    config_value = RepresentationConfig(mode=variant.representation_mode, jl_target_dim=variant.jl_dimension or 256, jl_epsilon=args.jl_epsilon, jl_random_seed=args.random_seed)
    start = time.perf_counter()
    # One database vector is used solely to initialise the deterministic JL matrix;
    # query vectors are the only timed workload reported after initialisation.
    representation = build_representation(context.raw_embeddings[:1], context.query_embeddings, config_value)
    if representation.query_vectors is None:
        raise RuntimeError("Query representation was not generated")
    return (time.perf_counter() - start) / max(1, len(context.queries))


def _warmup(scheme: OurDPRAGScheme, output: Any, args: argparse.Namespace) -> None:
    if args.warmup_queries <= 0:
        return
    warm_output = type(output)(**{**output.__dict__, "query_vectors": output.query_vectors[: min(args.warmup_queries, len(output.query_vectors))]})
    run_scheme_retrieval(warm_output, args.top_k, args.ef_search, args.M, args.ef_construction, args.hnsw_space, args.hnsw_seed)


def _parse_scales(raw: str) -> list[float]:
    values = sorted({float(value.strip()) for value in raw.split(",") if value.strip()})
    if not values or any(value <= 0 for value in values):
        raise ValueError("--utility-scales requires one or more positive values")
    return values


def _parse_variants(raw: str) -> list[VariantConfig]:
    keys = [value.strip().lower() for value in raw.split(",") if value.strip()]
    invalid = sorted(set(keys) - set(VARIANTS))
    if invalid or not keys:
        raise ValueError(f"--schemes supports {', '.join(VARIANTS)}; invalid: {invalid}")
    return [VARIANTS[key] for key in dict.fromkeys(keys)]


def _validate_args(args: argparse.Namespace) -> None:
    if args.top_k < 5 or args.sample_chunks <= 0 or args.num_queries <= 0 or args.timing_repetitions <= 0 or args.source_document_pool <= 1:
        raise ValueError("top-k must be >= 5 and sample/query/repetition counts must be positive")
    if args.query_max_chars < 0 or args.max_sensitive_targets < 0 or args.density_knn_k <= 0:
        raise ValueError("query/attack limits must be non-negative and density k positive")
    if args.shadow_samples_per_class <= args.density_knn_k:
        raise ValueError("--shadow-samples-per-class must exceed --density-knn-k")


def _load_source_document_pool(knowledge_base: Path, limit: int) -> list[dict[str, str]]:
    documents: list[dict[str, str]] = []
    for document in iter_documents_recursive(knowledge_base):
        documents.append(document)
        if len(documents) >= limit:
            break
    if len(documents) < 2:
        raise RuntimeError("The source-document pool contains fewer than two readable documents")
    return documents


def _metadata(args: argparse.Namespace, context: FixedQueryContext, state: dict[str, Any], variant: VariantConfig | None) -> dict[str, Any]:
    metadata = {"experiment": "utility_scale_security_utility_scan", "variant": variant.scheme_name if variant else "all", "utility_scale_note": "utility_scale changes the existing actual per-dimension Gaussian sampling path only", "privacy_parameter_note": "nominal calibration epsilon/sigma are not a strict global (epsilon, delta)-DP guarantee; actual_sigma_per_dim = nominal_sigma * utility_scale / sqrt(vector_dim)", "fixed_query_protocol": context.metadata, "attack_state": {"sensitive_types": state.get("sensitive_types"), "membership_source_document_counts": state.get("membership_source_document_counts")}, "arguments": vars(args)}
    return metadata


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, default=str)


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
