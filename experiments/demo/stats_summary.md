# 实验汇总

- 统计方法版本: `chopinote-exp-stats/1.0`
- 统计单元: training_run (one seed per run)
- bootstrap: 5000 次 (seed=20261225)
- 多重比较校正: holm_bonferroni (within metric across trials)
- 失败/中断的 run 不计入均值，绝不当 0 分；样本量不足标 exploratory。

## suite: cpu_tiny_demo

- baseline 完成 run 数: 1 / 1

### baseline (cpu-tiny)
- runs=1 completed=1 failed=0 seeds=[42]

| 指标 | n | mean | std | Δ vs baseline | 95% CI | g | p(holm) | 说明 |
|---|---|---|---|---|---|---|---|---|
| train_loss | 1 | 5.608 | — | — | — | — | — | baseline |
| validation_loss | 1 | 6.415 | — | — | — | — | — | baseline |
| token_loss | 1 | 5.604 | — | — | — | — | — | baseline |
| eval_score_mean | 1 | 0.5905 | — | — | — | — | — | baseline |
| eval_score_min | 1 | 0.5833 | — | — | — | — | — | baseline |
| analysis_voice_independence_mean | 1 | 0.4542 | — | — | — | — | — | baseline |
| analysis_theory_mean | 1 | 0.3 | — | — | — | — | — | baseline |
| throughput_tokens_per_sec | 1 | 2902 | — | — | — | — | — | baseline |
| step_time_sec | 1 | 0.3529 | — | — | — | — | — | baseline |
| eval_diversity_mean | 1 | 1.602 | — | — | — | — | — | baseline |
| eval_novelty_mean | 1 | 0 | — | — | — | — | — | baseline |
| eval_samples | 1 | 2 | — | — | — | — | — | baseline |
| eval_score_max | 1 | 0.5977 | — | — | — | — | — | baseline |
| eval_success | 1 | 2 | — | — | — | — | — | baseline |
| grad_norm | 1 | 2.828 | — | — | — | — | — | baseline |
| learning_rate | 1 | 0 | — | — | — | — | — | baseline |
| train_steps_logged | 1 | 20 | — | — | — | — | — | baseline |
| validation_loss_min | 1 | 6.415 | — | — | — | — | — | baseline |

## suite: infer_demo

- baseline 完成 run 数: 1 / 1

### baseline (infer)
- runs=1 completed=1 failed=0 seeds=[42]

| 指标 | n | mean | std | Δ vs baseline | 95% CI | g | p(holm) | 说明 |
|---|---|---|---|---|---|---|---|---|
| eval_score_mean | 1 | 0.5855 | — | — | — | — | — | baseline |
| eval_score_min | 1 | 0.5613 | — | — | — | — | — | baseline |
| bench_l1_pass_rate | 1 | 1 | — | — | — | — | — | baseline |
| bench_l4_key_match_rate | 1 | 1 | — | — | — | — | — | baseline |
| bench_l4_time_sig_match_rate | 1 | 1 | — | — | — | — | — | baseline |
| bench_l4_motif_recurrence_rate | 1 | 0 | — | — | — | — | — | baseline |
| bench_l3_parallel_fifths_per_100_bars | 1 | 3.125 | — | — | — | — | — | baseline |
| bench_l3_parallel_octaves_per_100_bars | 1 | 6.25 | — | — | — | — | — | baseline |
| bench_l3_voice_distance_per_100_bars | 1 | 15.62 | — | — | — | — | — | baseline |
| bench_failure_rate | 1 | 0 | — | — | — | — | — | baseline |
| analysis_voice_independence_mean | 1 | 0.4634 | — | — | — | — | — | baseline |
| analysis_theory_mean | 1 | 0.175 | — | — | — | — | — | baseline |
| bench_l3_leading_tone_per_100_bars | 1 | 34.38 | — | — | — | — | — | baseline |
| bench_l3_voice_crossing_per_100_bars | 1 | 90.62 | — | — | — | — | — | baseline |
| bench_l4_contour_recurrence_rate | 1 | 1 | — | — | — | — | — | baseline |
| bench_n_expected | 1 | 1 | — | — | — | — | — | baseline |
| bench_n_legal | 1 | 1 | — | — | — | — | — | baseline |
| eval_diversity_mean | 1 | 0.9325 | — | — | — | — | — | baseline |
| eval_novelty_mean | 1 | 0.6515 | — | — | — | — | — | baseline |
| eval_samples | 1 | 2 | — | — | — | — | — | baseline |
| eval_score_max | 1 | 0.6097 | — | — | — | — | — | baseline |
| eval_success | 1 | 2 | — | — | — | — | — | baseline |

