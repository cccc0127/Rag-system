# Our DP-RAG utility_scale 安全—效用扫描

本目录是独立的第五阶段实验：在固定 Enron 数据库、固定普通 query 集、固定随机种子下，扫描 `utility_scale` 对三种 Our DP-RAG 变体的检索效用、时延和既有攻击指标的影响。它不包含 Private RAG-RP、DCPE+DCE 或 CKKS，也不替代已有四个独立安全实验。

比较的内部变体为：

- `Our DP-RAG-NoJL`
- `Our DP-RAG-JL768`
- `Our DP-RAG-JL256`

## 固定 query 协议

源文档以当前 Enron 数据中的 `filename`（知识库下的相对邮件路径）识别。扫描器先用 `--query-split-seed` 按源文档划分：默认 20% 邮件只用于生成普通检索 query，剩余 80% 邮件才分块构建数据库。因此同一封邮件的 chunk 不会同时出现在数据库和普通 query 来源中。

为避免一次将超大 Enron 文件树全部载入内存，默认从现有按路径排序的读取逻辑中取前 `--source-document-pool 2000` 个可读源文档，之后才进行上述随机、可复现的源文档划分。该上限、来源 ID 摘要和种子会写入元数据；论文正式运行应固定该值，不同规模/参数实验也必须使用同一个 pool。

普通 query 文本及其原始 embedding 在运行开始时只生成/编码一次，并在全部 `scheme × utility_scale × repetition` 中复用。`results/summary/fixed_query_protocol.json` 保存来源集合与 query 文本的 SHA-256 摘要，不保存 query 原文或任何敏感实体。敏感检索攻击使用的是另一组从数据库敏感 chunk 去标识化构造的攻击 query；该组同样在运行开始时固定并由所有配置复用。

成员推断沿用既有的四组源文档互斥 target/shadow 划分，并在本次扫描中只构造一次，以保证所有配置看到相同攻击样本。

## 指标

效用/性能：Recall@5、MRR@5、数据库表示/保护时间、HNSW 建库时间、平均 query 表示时间、平均 ANN 时间、端到端 query 时间和向量维度。

安全：

- 敏感检索：`sensitive_target_recall_at_5`（目标敏感 chunk 暴露，低为好）；
- 向量关联：Top-1/Top-5/MRR 身份恢复率（低为好）；
- 属性推断：`attribute_roc_auc`、攻击优势、TPR@1% FPR（AUC 接近 0.5 较难攻击）；
- 成员推断：两个既有 shadow attacker 中较强者的 ROC-AUC、攻击优势、低 FPR TPR（AUC 接近 0.5 较难攻击）。

不同攻击的数值不被合并成单一“总安全分数”。攻击失败或标签不足会写为 `NaN`，并记录 `failure_reason`，不会伪造为 0。

## 隐私参数边界

`nominal_calibration_epsilon` 和 `nominal_calibration_sigma` 是当前 `AnalyticGaussianCalibrator` 的名义校准参数。实际采样使用：

`actual_sigma_per_dim = nominal_calibration_sigma × utility_scale / sqrt(vector_dim)`。

因此本实验记录这些数值用于审计，但不能将名义 epsilon/sigma 直接表述为严格全局 `(epsilon, delta)`-DP 保证；安全结论必须结合攻击实验和后续一致的理论证明。

## 输出

```text
results/
  summary/
    utility_scale_security_utility_summary.csv
    raw_repetition_results.csv
    fixed_query_protocol.json
    experiment_metadata.json
    *.png / *.pdf                 # 跨方案曲线与 Pareto 图
  Our_DP_RAG_NoJL/
  Our_DP_RAG_JL768/
  Our_DP_RAG_JL256/
    per_scale_results.csv
    experiment_metadata.json
    *.png / *.pdf                 # 单方案曲线与 Pareto 图
```

重复运行只影响计时标准差；数据库、普通 query、攻击样本和噪声种子均固定。汇总 CSV 是每个 `scheme × utility_scale` 的均值，原始重复记录保存在 `raw_repetition_results.csv`。

## 命令

快速 smoke test：

```bash
python3 comparison_experiments/security_experiments/utility_scale_tradeoff/runner.py \
  --sample-chunks 40 --num-queries 4 \
  --utility-scales 0.01,0.1 --schemes no_jl,jl256 \
  --timing-repetitions 1 --warmup-queries 0 \
  --membership-samples-per-class 10 --shadow-samples-per-class 10 \
  --bootstrap-samples 20 --density-knn-k 3
```

完整扫描：

```bash
python3 comparison_experiments/security_experiments/utility_scale_tradeoff/runner.py \
  --sample-chunks 500 --num-queries 50 \
  --utility-scales 0.001,0.003,0.01,0.03,0.05,0.1,0.2 \
  --schemes no_jl,jl768,jl256 --timing-repetitions 3
```

只扫描 JL256 并临时关闭耗时的成员推断：

```bash
python3 comparison_experiments/security_experiments/utility_scale_tradeoff/runner.py \
  --schemes jl256 --utility-scales 0.01,0.05,0.1 \
  --disable-membership-inference
```

默认启用全部四类攻击；关闭开关只适用于调试，不能作为完整安全结论。
