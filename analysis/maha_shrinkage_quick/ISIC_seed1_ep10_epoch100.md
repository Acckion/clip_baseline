# ISIC Shrinkage Quick Diagnostic (10 episodes)

## Configuration
- dataset: ISIC (K=7 classes)
- seed: 1, n_episodes: 10, finetune_epoch: 100
- feature: post-projection 512-d L2-normalized
- variance estimator: BIASED (divide by N)
- eps: 0.0001

## Sanity checks
| Check | Expected | Actual | PASS/FAIL |
|---|---|---|---|
| cosine ≡ normalized Euclidean | ≥0.999 | 1.0000 | PASS |
| unit-shrink λ=1 ≡ normalized Euclidean | ≥0.999 | 1.0000 | PASS |
| score shape = [Q, 5] | yes | True | PASS |
| local label in [0, 4] | yes | True | PASS |
| trace-normalized per-class mean ≈ 1 | small | see diagnostics | (per-class errors below) |

## Main results table (10-episode mean ± std)
| Method | λ | Mean acc ± std | Δ vs cosine | Agreement with cosine |
|---|---|---|---|---|
| B_image_cosine | — | 53.07% ± 8.07% | +0.00pp | 100.00% |
| C_norm_euclidean | — | 53.07% ± 8.07% | +0.00pp | 100.00% |
| F_raw_maha | — | 53.47% ± 8.35% | +0.40pp | 91.87% |
| F_iso_maha | — | 54.00% ± 8.94% | +0.93pp | 92.40% |
| F_trace_maha | — | 53.33% ± 8.07% | +0.27pp | 96.13% |
| F_unit_shrink_lam0.00 | 0.00 | 53.33% ± 8.07% | +0.27pp | 96.13% |
| F_unit_shrink_lam0.25 | 0.25 | 52.80% ± 8.18% | -0.27pp | 97.07% |
| F_unit_shrink_lam0.50 | 0.50 | 52.67% ± 8.01% | -0.40pp | 98.40% |
| F_unit_shrink_lam0.75 | 0.75 | 53.07% ± 8.26% | +0.00pp | 98.80% |
| F_unit_shrink_lam1.00 | 1.00 | 53.07% ± 8.07% | +0.00pp | 100.00% |
| F_shared_shrink_lam0.00 | 0.00 | 53.33% ± 8.07% | +0.27pp | 96.13% |
| F_shared_shrink_lam0.25 | 0.25 | 52.93% ± 8.43% | -0.13pp | 97.07% |
| F_shared_shrink_lam0.50 | 0.50 | 52.67% ± 8.13% | -0.40pp | 97.20% |
| F_shared_shrink_lam0.75 | 0.75 | 52.93% ± 8.22% | -0.13pp | 97.33% |
| F_shared_shrink_lam1.00 | 1.00 | 53.47% ± 7.94% | +0.40pp | 98.00% |

## Per-episode results
| Ep | B (cosine) | F (raw Maha) | F-trace | F-iso | unit λ=0.5 | unit λ=1.0 | shared λ=0.5 |
|---|---|---|---|---|---|---|---|
| 0 | 58.67 | 60.00 | 58.67 | 60.00 | 58.67 | 58.67 | 58.67 |
| 1 | 53.33 | 56.00 | 53.33 | 53.33 | 53.33 | 53.33 | 53.33 |
| 2 | 48.00 | 45.33 | 46.67 | 48.00 | 46.67 | 48.00 | 46.67 |
| 3 | 34.67 | 36.00 | 34.67 | 33.33 | 34.67 | 34.67 | 33.33 |
| 4 | 53.33 | 53.33 | 54.67 | 53.33 | 53.33 | 53.33 | 54.67 |
| 5 | 46.67 | 46.67 | 49.33 | 49.33 | 46.67 | 46.67 | 48.00 |
| 6 | 57.33 | 56.00 | 58.67 | 58.67 | 58.67 | 57.33 | 58.67 |
| 7 | 58.67 | 62.67 | 57.33 | 64.00 | 56.00 | 58.67 | 56.00 |
| 8 | 61.33 | 60.00 | 62.67 | 61.33 | 61.33 | 61.33 | 60.00 |
| 9 | 58.67 | 58.67 | 57.33 | 58.67 | 57.33 | 58.67 | 57.33 |

## Per-class variance diagnostics (ep 0)
| active class | mean var | min | max | max/min |
|---|---|---|---|---|
| 2 | 0.001165 | 0.000206 | 0.012897 | 62.69 |
| 3 | 0.001023 | 0.000235 | 0.013415 | 57.17 |
| 4 | 0.001282 | 0.000281 | 0.016348 | 58.21 |
| 5 | 0.001131 | 0.000203 | 0.022521 | 110.97 |
| 6 | 0.001069 | 0.000102 | 0.008156 | 80.04 |

Across-class variance scale:
  max(s_c)/min(s_c) = 1.25
  CV(s_c) = 0.0783

Trace normalization verification (should be ≈ 1.0 per class):
  class 2: |mean(var_shape) - 1| = 0.000000e+00
  class 3: |mean(var_shape) - 1| = 0.000000e+00
  class 4: |mean(var_shape) - 1| = 1.192093e-07
  class 5: |mean(var_shape) - 1| = 0.000000e+00
  class 6: |mean(var_shape) - 1| = 0.000000e+00

## Conclusion (10 episodes, qualitative only)
- trace_maha (53.33%) - raw_maha (53.47%) = -0.13pp
- iso_maha (54.00%) - raw_maha (53.47%) = +0.53pp
- iso_maha (54.00%) - trace_maha (53.33%) = +0.67pp
- best unit-shrink λ = 0 (53.33%)
- best shared-shrink λ = 1.0 (53.47%)
- max(unit_lams) - cos = +0.27pp
- max(shared_lams) - cos = +0.40pp
- max(unit_lams) - max(shared_lams) = -0.13pp

Interpretation (apply spec §八 cases):
  Case E: shrinkage improvement ≤ 2pp over cosine → marginal, full run optional
