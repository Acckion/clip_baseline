# Fisher Calibrated Margin — ISIC (20 episodes)

## Configuration
- dataset: ISIC  (K=7 classes)
- seed: 1,  n_episodes: 20,  finetune_epoch: 100
- tir_layer: 10  (pre-projection 768-d patch features)
- oracle_max_per_class: 200  (0=unlimited)
- M0=1.5, tau_M=0.5, alpha_fuse=0.3

## Aggregated diagnostics
| Diagnostic | Metric | Value | Pass threshold | PASS/FAIL |
|---|---|---|---|---|
| D1 | Pearson(S3) - Pearson(S1) | -0.1491 | >= +0.02 | FAIL |
| D2 | AUC(hard pair) | 0.3940 | > 0.55 | FAIL |
| D3 | |Δacc(S1) - Δacc(S3)| | 0.0000 | <= 0.005 | PASS |
| D5 | M(easy) / M(hard) | 0.889 | > 1.30 | FAIL |

**Verdict: NO-GO  (1/4 pass)**

## D1 detail (counterfactual correlation, per-method)
| Method | mean Pearson | std |
|---|---|---|
| S1 (baseline) | 0.9755 | 0.0038 |
| S3 (calibrated) | 0.8264 | 0.1685 |
| S4 (calibrated) | 0.0813 | 0.1126 |

## D3 detail (top-10 patch removal Δacc)
| Method | mean Δacc (orig - removed) | std |
|---|---|---|
| S1 | +0.0000 | 0.0000 |
| S3 | +0.0000 | 0.0000 |
| S4 | +0.0000 | 0.0000 |

## D4 detail (per-image Spearman of margin rank, calibration vs baseline)
| Method | mean rho | std | min | max |
|---|---|---|---|---|
| S3 | 0.9098 | 0.1306 | 0.1037 | 1.0000 |
| S4 | 0.3900 | 0.1185 | -0.1409 | 0.9283 |

## D2 detail (hard pair AUC, per episode)
| Episode | AUC | n_pairs | mean_M | mean_err |
|---|---|---|---|---|
| 0 | 0.3900 | 20 | 0.303 | 0.237 |
| 1 | 0.0521 | 20 | 1.626 | 0.220 |
| 2 | 0.2121 | 20 | 0.446 | 0.223 |
| 3 | 0.3438 | 20 | 0.279 | 0.207 |
| 4 | 0.5469 | 20 | 0.155 | 0.200 |
| 5 | 0.4533 | 20 | 0.174 | 0.203 |
| 6 | 0.5600 | 20 | 0.187 | 0.203 |
| 7 | 0.5152 | 20 | 0.737 | 0.240 |
| 8 | 0.6566 | 20 | 0.195 | 0.240 |
| 9 | 0.2967 | 20 | 0.516 | 0.227 |
| 10 | 0.5469 | 20 | 0.204 | 0.220 |
| 11 | 0.1771 | 20 | 0.301 | 0.240 |
| 12 | 0.2344 | 20 | 0.534 | 0.200 |
| 13 | 0.2857 | 20 | 0.321 | 0.227 |
| 14 | 0.4583 | 20 | 0.512 | 0.217 |
| 15 | 0.3200 | 20 | 0.171 | 0.223 |
| 16 | 0.3571 | 20 | 0.135 | 0.207 |
| 17 | 0.3854 | 20 | 0.290 | 0.223 |
| 18 | 0.5152 | 20 | 0.578 | 0.227 |
| 19 | 0.5733 | 20 | 0.171 | 0.207 |

## D5 detail (easy/hard M ratio, per episode)
| Episode | ratio | n_easy | n_hard | mean_easy_M | mean_hard_M |
|---|---|---|---|---|---|
| 0 | 0.841 | 10 | 10 | 0.277 | 0.330 |
| 1 | 0.206 | 12 | 8 | 0.640 | 3.105 |
| 2 | 0.680 | 11 | 9 | 0.368 | 0.541 |
| 3 | 0.898 | 12 | 8 | 0.267 | 0.297 |
| 4 | 1.422 | 16 | 4 | 0.165 | 0.116 |
| 5 | 0.962 | 15 | 5 | 0.173 | 0.180 |
| 6 | 1.153 | 15 | 5 | 0.193 | 0.168 |
| 7 | 0.658 | 9 | 11 | 0.573 | 0.871 |
| 8 | 1.317 | 9 | 11 | 0.224 | 0.170 |
| 9 | 0.844 | 13 | 7 | 0.484 | 0.574 |
| 10 | 1.058 | 4 | 16 | 0.214 | 0.202 |
| 11 | 0.624 | 8 | 12 | 0.221 | 0.355 |
| 12 | 0.653 | 16 | 4 | 0.483 | 0.739 |
| 13 | 0.842 | 6 | 14 | 0.284 | 0.337 |
| 14 | 1.102 | 12 | 8 | 0.532 | 0.483 |
| 15 | 0.896 | 10 | 10 | 0.162 | 0.180 |
| 16 | 0.947 | 14 | 6 | 0.133 | 0.140 |
| 17 | 0.890 | 8 | 12 | 0.270 | 0.303 |
| 18 | 0.786 | 11 | 9 | 0.515 | 0.655 |
| 19 | 0.999 | 15 | 5 | 0.171 | 0.171 |

## Per-episode cosine accuracy (sanity check)
Mean cosine accuracy = 12.20% (sanity: should be similar to baseline)

## M_ab summary (off-diagonal)
| Episode | mean | std | min | max |
|---|---|---|---|---|
| 0 | 0.303 | 0.112 | 0.116 | 0.526 |
| 1 | 1.626 | 1.607 | 0.239 | 5.205 |
| 2 | 0.446 | 0.166 | 0.196 | 0.741 |
| 3 | 0.279 | 0.109 | 0.107 | 0.413 |
| 4 | 0.155 | 0.104 | 0.068 | 0.441 |
| 5 | 0.174 | 0.079 | 0.073 | 0.321 |
| 6 | 0.187 | 0.061 | 0.097 | 0.320 |
| 7 | 0.737 | 0.942 | 0.157 | 3.362 |
| 8 | 0.195 | 0.175 | 0.069 | 0.688 |
| 9 | 0.516 | 0.421 | 0.129 | 1.321 |
| 10 | 0.204 | 0.097 | 0.077 | 0.418 |
| 11 | 0.301 | 0.115 | 0.155 | 0.474 |
| 12 | 0.534 | 0.303 | 0.160 | 1.346 |
| 13 | 0.321 | 0.075 | 0.210 | 0.487 |
| 14 | 0.512 | 0.352 | 0.093 | 1.219 |
| 15 | 0.171 | 0.037 | 0.099 | 0.211 |
| 16 | 0.135 | 0.061 | 0.057 | 0.276 |
| 17 | 0.290 | 0.210 | 0.100 | 0.863 |
| 18 | 0.578 | 0.416 | 0.115 | 1.596 |
| 19 | 0.171 | 0.045 | 0.074 | 0.238 |

## Conclusion
≤2/4 diagnostics PASS. **NO-GO**: the per-class-pair Fisher margin does not provide a reliable signal that improves over the cosine margin in the patch token space. Recommend archiving the idea and pivoting to a different direction.
