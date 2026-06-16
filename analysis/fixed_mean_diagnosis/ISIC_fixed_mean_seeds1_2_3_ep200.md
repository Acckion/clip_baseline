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
| projected_512_raw | `1_support_mean_cosine` | 40.75% ± 0.09% | 40.86% ± 0.11% | 40.75% |
| projected_512_raw | `2_support_mean_euclidean_norm` | 40.75% ± 0.09% | 40.86% ± 0.11% | 40.75% |
| projected_512_raw | `3_support_mean_euclidean_raw` | 40.94% ± 0.17% | 41.05% ± 0.25% | 40.94% |
| projected_512_raw | `4_support_diag_maha` | 36.10% ± 0.62% | 36.13% ± 0.72% | 36.10% |
| projected_512_raw | `5_support_shared_maha` | 42.54% ± 0.14% | 42.66% ± 0.22% | 42.54% |
| projected_512_raw | `6_oracle_diag_maha` | 43.44% ± 0.29% | 43.44% ± 0.43% | 43.44% |
| projected_512_raw | `7_oracle_shared_maha` | 42.44% ± 0.23% | 42.55% ± 0.32% | 42.44% |
| projected_512_raw | `8_oracle_diag_qda` | 44.53% ± 0.20% | 44.64% ± 0.36% | 44.53% |
| projected_512_raw | `9_full_stat_cosine` | 56.67% ± 0.57% | 56.85% ± 0.62% | 56.67% |
| projected_512_raw | `10_full_stat_maha` | 55.73% ± 1.01% | 55.64% ± 0.90% | 55.73% |
| projected_512_raw | `11_full_stat_qda` | 60.23% ± 0.40% | 60.39% ± 0.38% | 60.23% |
| projected_512_norm | `1_support_mean_cosine` | 40.79% ± 0.07% | 40.90% ± 0.13% | 40.79% |
| projected_512_norm | `2_support_mean_euclidean_norm` | 40.79% ± 0.07% | 40.90% ± 0.13% | 40.79% |
| projected_512_norm | `3_support_mean_euclidean_raw` | 40.82% ± 0.09% | 40.93% ± 0.15% | 40.82% |
| projected_512_norm | `4_support_diag_maha` | 40.01% ± 0.52% | 40.07% ± 0.60% | 40.01% |
| projected_512_norm | `5_support_shared_maha` | 42.11% ± 0.14% | 42.22% ± 0.22% | 42.11% |
| projected_512_norm | `6_oracle_diag_maha` | 43.39% ± 0.22% | 43.39% ± 0.37% | 43.39% |
| projected_512_norm | `7_oracle_shared_maha` | 42.31% ± 0.25% | 42.42% ± 0.37% | 42.31% |
| projected_512_norm | `8_oracle_diag_qda` | 20.32% ± 0.25% | 20.74% ± 0.53% | 20.32% |
| projected_512_norm | `9_full_stat_cosine` | 56.67% ± 0.57% | 56.85% ± 0.62% | 56.67% |
| projected_512_norm | `10_full_stat_maha` | 21.21% ± 0.73% | 21.16% ± 0.51% | 21.21% |
| projected_512_norm | `11_full_stat_qda` | 20.52% ± 0.38% | 20.45% ± 0.11% | 20.52% |

## 5. Paired comparisons (per-query, across all episodes × seeds)

### feature space: projected_512_raw

| comparison | Δ (pp) | McNemar n01/n10 | p-value |
|---|---|---|---|
| `4_support_diag_maha` → `6_oracle_diag_maha` (support-cov → oracle-cov (class-specific Maha)) | +7.34 | 7980/4678 | 2.11e-191 |
| `5_support_shared_maha` → `7_oracle_shared_maha` (support-cov → oracle-cov (shared Maha)) | -0.10 | 613/659 | 0.207 |
| `1_support_mean_cosine` → `6_oracle_diag_maha` (cosine → oracle-class-Maha) | +2.69 | 3584/2375 | 1.44e-55 |
| `6_oracle_diag_maha` → `10_full_stat_maha` (5-shot-mean+oracle-cov → oracle-mean+oracle-cov (Maha)) | +12.29 | 10263/4732 | 0 |
| `8_oracle_diag_qda` → `11_full_stat_qda` (5-shot-mean+oracle-cov+QDA → oracle-mean+oracle-cov+QDA) | +15.70 | 11354/4287 | 0 |
| `6_oracle_diag_maha` → `8_oracle_diag_qda` (oracle-Maha → oracle-QDA (class-volume correction)) | +1.09 | 2628/2138 | 1.35e-12 |
| `6_oracle_diag_maha` → `7_oracle_shared_maha` (oracle class-Maha → oracle shared-Maha) | -1.00 | 2358/2806 | 4.84e-10 |

### feature space: projected_512_norm

| comparison | Δ (pp) | McNemar n01/n10 | p-value |
|---|---|---|---|
| `4_support_diag_maha` → `6_oracle_diag_maha` (support-cov → oracle-cov (class-specific Maha)) | +3.38 | 4964/3442 | 3.88e-62 |
| `5_support_shared_maha` → `7_oracle_shared_maha` (support-cov → oracle-cov (shared Maha)) | +0.20 | 547/456 | 0.00446 |
| `1_support_mean_cosine` → `6_oracle_diag_maha` (cosine → oracle-class-Maha) | +2.60 | 3527/2356 | 7.09e-53 |
| `6_oracle_diag_maha` → `10_full_stat_maha` (5-shot-mean+oracle-cov → oracle-mean+oracle-cov (Maha)) | -22.18 | 4905/14886 | 0 |
| `8_oracle_diag_qda` → `11_full_stat_qda` (5-shot-mean+oracle-cov+QDA → oracle-mean+oracle-cov+QDA) | +0.19 | 9233/9146 | 0.526 |
| `6_oracle_diag_maha` → `8_oracle_diag_qda` (oracle-Maha → oracle-QDA (class-volume correction)) | -23.07 | 6179/16560 | 0 |
| `6_oracle_diag_maha` → `7_oracle_shared_maha` (oracle class-Maha → oracle shared-Maha) | -1.08 | 2320/2808 | 1.01e-11 |

## 6. Mean-error diagnostic (per episode)

For each episode, compute `||mu_support_c - mu_oracle_c||` in normalized and raw 512-d space, then correlate with episode accuracy / per-method improvement.

### feature space: projected_512_raw

| metric | Pearson (Δ vs mean_err_norm) | Spearman |
|---|---|---|
| `1_support_mean_cosine` ep-acc vs mean_err_norm | -0.185 | -0.165 |
| `6_oracle_diag_maha` ep-acc vs mean_err_norm | -0.124 | -0.097 |
| `8_oracle_diag_qda` ep-acc vs mean_err_norm | -0.167 | -0.139 |
| `6_oracle_diag_maha` − `4_support_diag_maha` vs mean_err_norm | +0.051 | +0.043 |
| `6_oracle_diag_maha` − `1_support_mean_cosine` vs mean_err_norm | -0.092 | -0.094 |

### feature space: projected_512_norm

| metric | Pearson (Δ vs mean_err_norm) | Spearman |
|---|---|---|
| `1_support_mean_cosine` ep-acc vs mean_err_norm | -0.196 | -0.168 |
| `6_oracle_diag_maha` ep-acc vs mean_err_norm | -0.124 | -0.092 |
| `8_oracle_diag_qda` ep-acc vs mean_err_norm | +0.017 | -0.014 |
| `6_oracle_diag_maha` − `4_support_diag_maha` vs mean_err_norm | +0.003 | -0.016 |
| `6_oracle_diag_maha` − `1_support_mean_cosine` vs mean_err_norm | -0.112 | -0.123 |

## 7. Conditional conclusions (auto)

> Conclusions are conditional on the observed deltas. Each conclusion is stated only if its condition is met.

### feature space: projected_512_raw

- **Oracle covariance > support covariance for class-Maha** (Δ=+7.34pp, McNemar p=2.11e-191). **Covariance estimation is a bottleneck when mean is fixed at 5-shot.**
- **full_stat_maha > 5-shot-mean + oracle-cov (Maha)** (Δ=+12.29pp). **Mean estimation is a bottleneck** (replacing 5-shot mean with oracle mean helps).
- shared ≈ class-specific for oracle-cov Maha (Δ=-1.00pp).
- **QDA > pure Maha** (oracle class-specific) (Δ=+1.09pp). **Class-volume correction (log|Σ|) is important.**
- **oracle-class-Maha > cosine** (Δ=+2.69pp, p=1.44e-55). Even with 5-shot mean, a class-specific Maha metric wins.

### feature space: projected_512_norm

- **Oracle covariance > support covariance for class-Maha** (Δ=+3.38pp, McNemar p=3.88e-62). **Covariance estimation is a bottleneck when mean is fixed at 5-shot.**
- full_stat_maha ≈ 5-shot-mean + oracle-cov (Maha) (Δ=-22.18pp). Mean is not the dominant bottleneck under fixed covariance.
- class-specific > shared for oracle-cov Maha (Δ=-1.08pp). Per-class structure is informative.
- QDA < pure Maha (oracle class-specific) (Δ=-23.07pp). Class-volume correction hurts in this space.
- **oracle-class-Maha > cosine** (Δ=+2.60pp, p=7.09e-53). Even with 5-shot mean, a class-specific Maha metric wins.

