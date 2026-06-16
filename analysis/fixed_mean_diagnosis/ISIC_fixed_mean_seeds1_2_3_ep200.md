# Fixed-5-shot-mean, Varying-Covariance Diagnosis

## 1. Protocol

- **Dataset**: `ISIC`, split = `novel`
- **K (classes)**: 7
- **Seeds**: [1, 2, 3]
- **Episode shape**: 5-way 5-shot, 15 query per class
- **# episodes per seed**: 200
- **Total episodes**: 600
- **Two pools per seed, per class** (disjoint):
  - **oracle_statistics_pool**: random 50% per class. Used to estimate Oracle Σ and Oracle mean (only for `oracle_*` and `full_stat_*` methods). NEVER sampled for episode support/query.
  - **episodic_evaluation_pool**: the other 50%. Sampled (with replacement if needed) to produce 5-way 5-shot support + 15 query.
- **Mean source**: per-episode, **5-shot support mean** (shared by ALL methods except `full_stat_*`).
- **Covariance source**: varies by method (see § 2).
- **Feature spaces**: ['projected_512_raw', 'projected_512_norm']
- **eps**: 0.0001
- **Protocol caveat**: `oracle_*` and `full_stat_*` results use a labeled **oracle pool** (50% of the target-domain labels). These are **NOT** few-shot results and must NOT be reported as deployable performance. They are diagnostic upper bounds.

## 2. Pool sizes per seed

### seed=1
- oracle pool total: **5008**
- eval pool total: **5007**
- per-class oracle count: {0: 556, 1: 3352, 2: 257, 3: 164, 4: 550, 5: 58, 6: 71}
- per-class eval count  : {0: 557, 1: 3353, 2: 257, 3: 163, 4: 549, 5: 57, 6: 71}
- episode support size: 5 per class = 25 total per episode
- episode query size:   15 per class = 75 total per episode

### seed=2
- oracle pool total: **5008**
- eval pool total: **5007**
- per-class oracle count: {0: 556, 1: 3352, 2: 257, 3: 164, 4: 550, 5: 58, 6: 71}
- per-class eval count  : {0: 557, 1: 3353, 2: 257, 3: 163, 4: 549, 5: 57, 6: 71}
- episode support size: 5 per class = 25 total per episode
- episode query size:   15 per class = 75 total per episode

### seed=3
- oracle pool total: **5008**
- eval pool total: **5007**
- per-class oracle count: {0: 556, 1: 3352, 2: 257, 3: 164, 4: 550, 5: 58, 6: 71}
- per-class eval count  : {0: 557, 1: 3353, 2: 257, 3: 163, 4: 549, 5: 57, 6: 71}
- episode support size: 5 per class = 25 total per episode
- episode query size:   15 per class = 75 total per episode

## 3. Methods

| # | name | mean source | covariance source | logdet? |
|---|---|---|---|---|
| 1 | `support_mean_cosine` | 5-shot support | n/a (cosine) | n/a |
| 2 | `support_mean_euclidean_norm` | 5-shot support | n/a (Euclidean on L2) | n/a |
| 3 | `support_mean_euclidean_raw` | 5-shot support | n/a (Euclidean on raw 512-d) | n/a |
| 4 | `support_diag_maha` | 5-shot support | 5-shot class-specific diagonal | no |
| 5 | `support_shared_maha` | 5-shot support | 5-shot pooled diagonal | no |
| 6 | `oracle_diag_maha` | 5-shot support | oracle pool class-specific diagonal | no |
| 7 | `oracle_shared_maha` | 5-shot support | oracle pool pooled diagonal | no |
| 8 | `oracle_diag_qda` | 5-shot support | oracle pool class-specific diagonal | **yes** |
| 9 | `full_stat_cosine` | **oracle pool mean** | n/a (cosine) | n/a |
| 10 | `full_stat_maha` | **oracle pool mean** | oracle pool class-specific diagonal | no |
| 11 | `full_stat_qda` | **oracle pool mean** | oracle pool class-specific diagonal | **yes** |

> **Sanity (auto-checked)**: methods 1 and 2 must produce identical predictions in `projected_512_norm` (cosine == Euclidean on unit vectors).
> **Sanity (auto-checked)**: methods 9, 10, 11 are NOT comparable to methods 1-8 because they change the mean source from 5-shot support to the oracle pool. They are reported as **many-shot upper bounds**, not as improvements over the 5-shot-mean methods.

## 4. Per-method accuracy (mean over seeds × episodes)

| space | method | overall | macro | balanced |
|---|---|---|---|---|
| projected_512_raw | `1_support_mean_cosine` | 14.66% ± 0.21% | 14.55% ± 0.18% | 14.66% |
| projected_512_raw | `2_support_mean_euclidean_norm` | 14.66% ± 0.21% | 14.55% ± 0.18% | 14.66% |
| projected_512_raw | `3_support_mean_euclidean_raw` | 14.67% ± 0.19% | 14.56% ± 0.16% | 14.67% |
| projected_512_raw | `4_support_diag_maha` | 13.84% ± 0.28% | 13.74% ± 0.33% | 13.84% |
| projected_512_raw | `5_support_shared_maha` | 14.69% ± 0.16% | 14.58% ± 0.13% | 14.69% |
| projected_512_raw | `6_oracle_diag_maha` | 14.36% ± 0.26% | 14.25% ± 0.24% | 14.36% |
| projected_512_raw | `7_oracle_shared_maha` | 14.74% ± 0.10% | 14.63% ± 0.07% | 14.74% |
| projected_512_raw | `8_oracle_diag_qda` | 14.72% ± 0.19% | 14.61% ± 0.18% | 14.72% |
| projected_512_raw | `9_full_stat_cosine` | 14.35% ± 0.61% | 14.24% ± 0.58% | 14.35% |
| projected_512_raw | `10_full_stat_maha` | 13.79% ± 0.84% | 13.68% ± 0.79% | 13.79% |
| projected_512_raw | `11_full_stat_qda` | 14.24% ± 0.72% | 14.13% ± 0.69% | 14.24% |
| projected_512_norm | `1_support_mean_cosine` | 14.66% ± 0.17% | 14.55% ± 0.14% | 14.66% |
| projected_512_norm | `2_support_mean_euclidean_norm` | 14.66% ± 0.17% | 14.55% ± 0.14% | 14.66% |
| projected_512_norm | `3_support_mean_euclidean_raw` | 14.67% ± 0.15% | 14.56% ± 0.12% | 14.67% |
| projected_512_norm | `4_support_diag_maha` | 14.11% ± 0.35% | 14.01% ± 0.37% | 14.11% |
| projected_512_norm | `5_support_shared_maha` | 14.64% ± 0.11% | 14.53% ± 0.09% | 14.64% |
| projected_512_norm | `6_oracle_diag_maha` | 14.36% ± 0.28% | 14.26% ± 0.26% | 14.36% |
| projected_512_norm | `7_oracle_shared_maha` | 14.69% ± 0.09% | 14.58% ± 0.05% | 14.69% |
| projected_512_norm | `8_oracle_diag_qda` | 14.86% ± 0.25% | 14.75% ± 0.28% | 14.86% |
| projected_512_norm | `9_full_stat_cosine` | 14.35% ± 0.61% | 14.24% ± 0.58% | 14.35% |
| projected_512_norm | `10_full_stat_maha` | 14.14% ± 0.11% | 14.02% ± 0.17% | 14.14% |
| projected_512_norm | `11_full_stat_qda` | 14.22% ± 0.13% | 14.10% ± 0.19% | 14.22% |

## 5. Paired comparisons (per-query, across all episodes × seeds)

### feature space: projected_512_raw

| comparison | Δ (pp) | McNemar n01/n10 | p-value |
|---|---|---|---|
| `4_support_diag_maha` → `6_oracle_diag_maha` (support-cov → oracle-cov (class-specific Maha)) | +0.51 | 3134/2903 | 0.00307 |
| `5_support_shared_maha` → `7_oracle_shared_maha` (support-cov → oracle-cov (shared Maha)) | +0.05 | 335/312 | 0.387 |
| `1_support_mean_cosine` → `6_oracle_diag_maha` (cosine → oracle-class-Maha) | -0.30 | 1449/1585 | 0.0142 |
| `6_oracle_diag_maha` → `10_full_stat_maha` (5-shot-mean+oracle-cov → oracle-mean+oracle-cov (Maha)) | -0.57 | 3006/3261 | 0.00133 |
| `8_oracle_diag_qda` → `11_full_stat_qda` (5-shot-mean+oracle-cov+QDA → oracle-mean+oracle-cov+QDA) | -0.48 | 3071/3288 | 0.00675 |
| `6_oracle_diag_maha` → `8_oracle_diag_qda` (oracle-Maha → oracle-QDA (class-volume correction)) | +0.37 | 1349/1184 | 0.00112 |
| `6_oracle_diag_maha` → `7_oracle_shared_maha` (oracle class-Maha → oracle shared-Maha) | +0.39 | 1435/1261 | 0.000859 |

### feature space: projected_512_norm

| comparison | Δ (pp) | McNemar n01/n10 | p-value |
|---|---|---|---|
| `4_support_diag_maha` → `6_oracle_diag_maha` (support-cov → oracle-cov (class-specific Maha)) | +0.25 | 2108/1995 | 0.0804 |
| `5_support_shared_maha` → `7_oracle_shared_maha` (support-cov → oracle-cov (shared Maha)) | +0.05 | 256/234 | 0.343 |
| `1_support_mean_cosine` → `6_oracle_diag_maha` (cosine → oracle-class-Maha) | -0.30 | 1421/1554 | 0.0155 |
| `6_oracle_diag_maha` → `10_full_stat_maha` (5-shot-mean+oracle-cov → oracle-mean+oracle-cov (Maha)) | -0.22 | 4366/4465 | 0.297 |
| `8_oracle_diag_qda` → `11_full_stat_qda` (5-shot-mean+oracle-cov+QDA → oracle-mean+oracle-cov+QDA) | -0.64 | 6397/6686 | 0.0118 |
| `6_oracle_diag_maha` → `8_oracle_diag_qda` (oracle-Maha → oracle-QDA (class-volume correction)) | +0.49 | 5568/5346 | 0.0344 |
| `6_oracle_diag_maha` → `7_oracle_shared_maha` (oracle class-Maha → oracle shared-Maha) | +0.33 | 1404/1257 | 0.00464 |

## 6. Mean-error diagnostic (per episode)

For each episode, compute `||mu_support_c - mu_oracle_c||` in normalized and raw 512-d space, then correlate with episode accuracy / per-method improvement.

### feature space: projected_512_raw

| metric | Pearson (Δ vs mean_err_norm) | Spearman |
|---|---|---|
| `1_support_mean_cosine` ep-acc vs mean_err_norm | -0.072 | -0.048 |
| `6_oracle_diag_maha` ep-acc vs mean_err_norm | -0.069 | -0.041 |
| `8_oracle_diag_qda` ep-acc vs mean_err_norm | -0.079 | -0.051 |
| `6_oracle_diag_maha` − `4_support_diag_maha` vs mean_err_norm | -0.074 | -0.097 |
| `6_oracle_diag_maha` − `1_support_mean_cosine` vs mean_err_norm | -0.000 | -0.045 |

### feature space: projected_512_norm

| metric | Pearson (Δ vs mean_err_norm) | Spearman |
|---|---|---|
| `1_support_mean_cosine` ep-acc vs mean_err_norm | -0.075 | -0.049 |
| `6_oracle_diag_maha` ep-acc vs mean_err_norm | -0.063 | -0.033 |
| `8_oracle_diag_qda` ep-acc vs mean_err_norm | -0.101 | -0.105 |
| `6_oracle_diag_maha` − `4_support_diag_maha` vs mean_err_norm | -0.067 | -0.103 |
| `6_oracle_diag_maha` − `1_support_mean_cosine` vs mean_err_norm | -0.017 | -0.065 |

## 7. Conditional conclusions (auto)

> Conclusions are conditional on the observed deltas. Each conclusion is stated only if its condition is met.

### feature space: projected_512_raw

- **Oracle covariance ≈ support covariance** for class-Maha (Δ=+0.51pp). **Covariance estimation is NOT the primary bottleneck under fixed 5-shot mean.**
- full_stat_maha ≈ 5-shot-mean + oracle-cov (Maha) (Δ=-0.57pp). Mean is not the dominant bottleneck under fixed covariance.
- shared ≈ class-specific for oracle-cov Maha (Δ=+0.39pp).
- oracle-class-Maha ≈ cosine (Δ=-0.30pp, p=0.0142).

### feature space: projected_512_norm

- **Oracle covariance ≈ support covariance** for class-Maha (Δ=+0.25pp). **Covariance estimation is NOT the primary bottleneck under fixed 5-shot mean.**
- full_stat_maha ≈ 5-shot-mean + oracle-cov (Maha) (Δ=-0.22pp). Mean is not the dominant bottleneck under fixed covariance.
- shared ≈ class-specific for oracle-cov Maha (Δ=+0.33pp).
- oracle-class-Maha ≈ cosine (Δ=-0.30pp, p=0.0155).

