# CKKS End-to-End Full Scan vs Our DP-RAG

This is independent of the legacy CKKS comparison. It reuses the project's
supplied `external_baselines/reward` TenSEAL CKKS primitive `(A-B)^2` through
the same parameter family and does not introduce another HE algorithm.

The CKKS database is encrypted once offline and cached. Online, a query is
encrypted once, compared against every encrypted document, and all encrypted
distance scores are returned to the client for decryption and Top-K sorting.
The server is not claimed to perform encrypted Top-K.

CKKS is exact full scan; Our DP-RAG variants use HNSW. Their privacy boundaries
and asymptotic costs differ, so this benchmark compares engineering workflow
costs and retrieval utility rather than equivalent privacy guarantees.

```bash
python3 comparison_experiments/ckks_end_to_end/runner.py \
  --sample-chunks 10 --num-queries 2 --timing-repetitions 1 --warmup-queries 0
```

Scale run:

```bash
python3 comparison_experiments/ckks_end_to_end/runner.py \
  --sample-chunks-list 10,20,50,100 --max-ckks-chunks 100
```

Scale results are written separately to
`comparison_experiments/results/ckks_end_to_end_scale_results.csv`. Their
figures are isolated under
`Result_picture/comparison/ckks_end_to_end/database_scale/`, not alongside
the single-point CKKS figures or in the project-wide `database_scale/`
directory. Each scheme uses a fixed distinct colour and marker: NoJL triangle,
JL768 square, JL256 diamond, CKKS star.

TenSEAL absence or a CKKS scale above the configured cap produces a real error
or explicit skip; no times are extrapolated. Serialized byte counts are
reported as communication volume, not simulated network latency.
