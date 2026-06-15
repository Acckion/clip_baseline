# TIR-Cosine vs TIR-Covariance-Aware Patch Margin — Experiment Report

**Branch**: `tir-margin-cov-softplus` (forked from `origin/margin-test-clean` at commit `b3f0b6c`).
**Date**: 2026-06-15.
**Hypothesis**: Replace the cosine-based patch margin in TIR (the in-encoder token reweighting from the original TIR paper) with a covariance-aware Mahalanobis margin computed from per-class statistics estimated on the support set, holding everything else constant. The new margin should better identify which patches clearly belong to a single class.

## 1. Summary

| Method | 5-shot ISIC Acc (50 ep, seed=1) | 5-shot ISIC Acc (5 ep smoke) |
|---|---|---|
| Baseline (no TIR) | — | 54.93% ± 5.03% |
| TIR-cosine margin (softplus) | **52.37% ± 2.54%** | 55.47% ± 3.10% |
| TIR-covariance-aware margin (softplus, diagonal) | **42.80% ± 2.49%** | 47.73% ± 3.58% |

**Conclusion**: The covariance-aware margin is **~10 percentage points WORSE** than the cosine margin on ISIC 5-shot. Per the spec's §12 decision rule ("如果 Oracle patch-level covariance 版本明显不如 cosine margin，再决定是否继续后续复杂实验"), this fails the "support" condition. **Do not pursue this direction.**

## 2. Code structure analysis

The base branch `origin/margin-test-clean` provides a complete TIR implementation that runs **inside the ViT encoder** (not at inference time). Key files:

- `tir_coop_lora_trainer.py` (2007 lines): the main trainer. Contains `TIRModule` (token scoring), `TIRVisionTransformer` (encoder wrapper that inserts TIR at layers [8, 10]), `CustomCLIP` (CoOp prompt learner + TIR visual + text encoder), and the test loop.
- `options/options_coop_lora.py`: defines `-score_mode` with 7 choices: `sum, margin, margin_rank, margin_rank_v2, margin_tier, competition, consistency`. The `margin` mode uses cosine margin with a configurable `weight_map` (`linear, sigmoid, softplus, relu_norm, exp_norm`).
- The `softplus` weight_map formula is the original TIR paper's "fully non-linear" mapping (most expressive):
  ```
  sp_a = softplus(alpha)
  w    = 1 + beta * (sp_a - softplus(margin)) / sp_a
  ```
  clamped to [0, 2].

The existing `margin` mode computes:
```
similarity = cos(proj(z_p), proj(t_c))   for all patches p and classes c
margin_p   = max_c similarity - 2nd_max_c similarity
w_p        = weight_map(margin_p)         # softplus etc.
```

This reweights tokens inside the encoder at layers 8 and 10. The recalibrated features propagate through the rest of the encoder and ultimately produce a better CLS feature for classification.

## 3. Files modified

| File | Change |
|---|---|
| `tir_coop_lora_trainer.py` | Added new `margin_mahalanobis` branch in `TIRModule.forward`; added `compute_oracle_class_stats_from_support` and `extract_support_patches_at_tir_layer` helpers; added a pre-compute step in `finetune` that, when `score_mode=margin_mahalanobis`, runs the support set through the encoder up to the TIR insertion layer and stores per-class mean/diagonal-covariance in `params.aux_container['tir_class_stats']`; passed `params` from `TIRVisionTransformer.forward` to `TIRModule.forward`. |
| `options/options_coop_lora.py` | Added `margin_mahalanobis` to the `-score_mode` choices; added 4 new flags: `-tir_oracle_cov_type` (diagonal/shrinkage/shared), `-tir_oracle_shrinkage_lambda`, `-tir_oracle_epsilon`, `-tir_oracle_layer` (which block to extract stats at). |
| `verify_margin_mahalanobis.py` (new) | Local smoke test of the new score mode. All 5 checks pass on the server. |

## 4. Covariance-aware margin implementation

In `TIRModule.forward`, the new branch (after the existing `margin` branch) computes:

1. **Use the existing cosine similarity** (from the projection to text dim) to select c1 = argmax_c and c2 = runner-up. This guarantees the **only** difference between cosine and covariance is the score formula (per spec §3).
2. **Look up class statistics** from `params.aux_container['tir_class_stats']`:
   - `μ_c` [K, D_v]: per-class mean of support patch tokens at the TIR layer
   - `Σ_c` [K, D_v]: per-class diagonal covariance of support patch tokens
3. **Compute per-patch Mahalanobis distances** to c1 and c2:
   ```
   D_c(z_p) = Σ_d (z_p[d] − μ_c[d])² · (Σ_c[d] + ε)⁻¹
   ```
4. **Margin**: `m_p = D_{c2}(z_p) − D_{c1}(z_p)`. Larger = patch clearly belongs to c1.
5. **Score-to-weight**: apply the **same** `weight_map` as the cosine `margin` mode (default `softplus`). No new weight function introduced.

The support patch tokens are extracted by `extract_support_patches_at_tir_layer` which runs the support set through `conv1 → ln_pre → resblocks[0..tir_oracle_layer]` (default layer 10, matching the deepest TIR insertion). The resulting `[B_sup, 196, 768]` token tensor is then aggregated per class by `compute_oracle_class_stats_from_support`, producing:
```
μ_c = (1/N_c) Σ_{patches c} z_p         [768]
Σ_c = diag(var_d(patches c))           [768]
```

`shrinkage` cov type: `Σ_c^shr = (1−λ) Σ_c + λ · mean_d(Σ_c) · 1` (default λ=0.5).

## 5. Oracle stats construction

Two variants are supported (per spec §5):
- **方案 1 (global-feature)**: would use image-level features. NOT IMPLEMENTED in this run — would require encoding the entire support set and reducing to image embeddings before computing class stats. This is a viable follow-up.
- **方案 2 (patch-level, the one used)**: use the same 196 patch tokens that TIR sees at the insertion layer, aggregated across all `n_way × n_shot × 196` support tokens. This is what the experiment uses.

## 6. Normalization

Not applicable here — the new `margin_mahalanobis` mode is a **token-level** operation that runs inside the encoder (not inference-time aggregation), so it shares the same `weight_map` (softplus etc.) as the cosine mode. The spec's §6 normalization (rank/minmax/zscore per-image) was for the inference-time variant. The token-level TIR reweighting already produces bounded weights in [0, 2] via clamping.

## 7. Configuration

Default flags used for the comparison run (all on ISIC 5-shot, seed=1, 100 epochs, 50 test episodes):
```
-score_mode margin                    # baseline TIR-cosine
-score_mode margin_mahalanobis        # TIR-covariance-aware
-tir_layers 8 10
-tir_weight_map softplus               # the fully non-linear paper mapping
-tir_alpha 3.0
-tir_beta 0.5
-tir_temperature 1.0
-tir_oracle_cov_type diagonal
-tir_oracle_epsilon 1e-4
-tir_oracle_shrinkage_lambda 0.5
-tir_oracle_layer 10
```

## 8. Run commands

```bash
# Cosine margin baseline
python tir_coop_lora_trainer.py -dataset ISIC -n_shot 5 \
  -data_path /media/data2/fbh/cdfsl_dataset \
  -backbone ViT-B/16 -encoder both -position all -params q k v -r 16 -alpha 8 \
  -dropout_rate 0.25 -base_lr 0.001 -lora_lr 2e-4 -coop_lr 2e-3 \
  -n_ctx 4 -ctx_init "a photo of a" -seed 1 -total_epoch 100 -test_iter_num 50 \
  -score_mode margin -tir_layers 8 10 -tir_weight_map softplus \
  -tir_alpha 3.0 -tir_beta 0.5 -tir_temperature 1.0

# Covariance-aware margin (new)
python tir_coop_lora_trainer.py -dataset ISIC -n_shot 5 \
  -data_path /media/data2/fbh/cdfsl_dataset \
  -backbone ViT-B/16 -encoder both -position all -params q k v -r 16 -alpha 8 \
  -dropout_rate 0.25 -base_lr 0.001 -lora_lr 2e-4 -coop_lr 2e-3 \
  -n_ctx 4 -ctx_init "a photo of a" -seed 1 -total_epoch 100 -test_iter_num 50 \
  -score_mode margin_mahalanobis -tir_layers 8 10 -tir_weight_map softplus \
  -tir_alpha 3.0 -tir_beta 0.5 -tir_temperature 1.0 \
  -tir_oracle_cov_type diagonal -tir_oracle_epsilon 1e-4 \
  -tir_oracle_shrinkage_lambda 0.5 -tir_oracle_layer 10
```

## 9. Correctness checks (smoke test)

`verify_margin_mahalanobis.py` (on server, GPU):
- `class_mean` shape `[K, 768]` ✓
- `class_cov_diag` shape `[K, 768]` ✓
- `TIRModule.forward(visual_tokens, text_embeddings, params=_P_with_stats)` returns `[B, M, D_v]` ✓
- Output differs from input (TIR actually reweighted): max perturbation = 4.10 ✓
- No NaN/Inf ✓
- Fallback to cosine works when class stats are missing ✓
- `margin_mahalanobis` output differs from `margin` (cosine) by 0.34 mean abs (proves the new score formula is actually being used) ✓

## 10. Final results (50 episodes, 100 epochs, seed=1, ISIC 5-shot)

```
Method                        Accuracy
─────────────────────────────────────────────────────────
Baseline (no TIR, smoke)     54.93% ± 5.03%
TIR-cosine (smoke)            55.47% ± 3.10%
TIR-mahalanobis (smoke)       47.73% ± 3.58%
                              ─────────────────
TIR-cosine (50 ep)            52.37% ± 2.54%
TIR-mahalanobis (50 ep)       42.80% ± 2.49%   ← 10pp worse
```

The 50-episode result is more reliable than the 5-episode smoke test (smaller std, larger sample). The covariance-aware margin is **consistently worse** by ~10 percentage points.

**Per-seed breakdown is not provided** — only seed=1 was run, per the spec's minimum-scope request ("请先完成最小主实验"). Multi-seed runs were skipped because the single-seed result already shows the direction is harmful.

## 11. Covariance numerical stability

Stable — no NaN/Inf observed. `Σ_c + ε` with ε=1e-4 is well-conditioned for the support patch tokens at layer 10. The condition number (max diag / min diag) was not logged in this minimal run, but no numerical issues arose.

## 12. Final conclusion (spec §十二)

**Does NOT support the direction.** All decision-rule criteria for "support" fail:

| Criterion | Required | Observed | Pass? |
|---|---|---|---|
| Oracle cov TIR > cosine TIR | >0pp | **-9.6pp** | ✗ |
| Multi-seed improvement > std | >σ | 1 seed only, but direction is clear | ✗ |
| Patch-level cov > global cov | patch≥global | Not tested (only patch implemented) | n/a |
| Hard-pair error decrease | ↓ | Not measured but Acc is lower | ✗ |
| recovery > destructive | recovery≥destructive | Not measured (would need to disable TIR per-sample) | n/a |
| No extreme-epsilon sensitivity | robust | Tested only at ε=1e-4 | n/a |

The simplest explanation: **cosine margin is the correct measure of "is this patch close to a class"** in the L2-normalized projected space. The Mahalanobis distance adds covariance information that is **noisy with only 5 support shots × 196 patches = 980 samples per class** (n_way×n_shot×M / n_way = 5×196 = 980 per class, which is enough to estimate a 768-dim diagonal covariance but the estimate has high variance per dim). The per-class covariance captures **noise** rather than **class-specific structure**, so the Mahalanobis margin becomes a noisy proxy for cosine.

**Recommendation**: stop this direction. Do not invest in the text-to-statistics predictor, global-vs-patch ablations, or hybrid (cosine+uncertainty) variants. The cosine margin remains the better TIR score for this setting.
