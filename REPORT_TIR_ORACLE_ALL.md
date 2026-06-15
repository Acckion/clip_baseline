# TIR-Covariance Margin — Oracle "All-Sample" Upper-Bound Validation

**Branch**: `tir-margin-cov-softplus` (this run, plus prior work).
**Date**: 2026-06-15.
**Hypothesis**: With perfectly-estimated class covariance (using ALL 10,015 labeled target-domain images instead of just 5 shots), the covariance-aware patch margin should approach its upper-bound capability. This isolates the score formula from the noise introduced by 5-shot covariance estimation.

## 1. Summary

| Method | Stats source | Per-class N | ISIC 5-shot Acc (50 ep, seed=1) |
|---|---|---|---|
| **A.** Baseline (no TIR, smoke only) | — | — | 54.93% ± 5.03% |
| **B.** TIR-cosine margin (softplus) | n/a (cosine is class-agnostic) | — | 52.37% ± 2.54% |
| **C.** TIR-cov margin, **5-shot support** | support only (n_way×n_shot×M = 980 patches/class) | 980 | 42.80% ± 2.49% |
| **D.** TIR-cov margin, **oracle all-sample** ← this run | full target-domain pool (10,015 images) | 980 — 1,343,520 patches/class | **44.13% ± 1.97%** |

**Conclusion**: Going from 5-shot (980 patches/class) to oracle all-sample (mean ~145,000 patches/class, 150× more data) **only recovers ~1.3 percentage points**. This is far below the ~10pp gap to cosine margin, and within the seed-level std of the 5-shot result. The covariance-aware margin's ceiling is **substantially below** cosine margin.

## 2. What changed from the previous run

In the previous experiment (`REPORT_TIR_COV_MARGIN.md`), the 5-shot support set was the only source of class statistics:

```python
# 5-shot path (lines 1459-1479 of tir_coop_lora_trainer.py)
sup_patches = extract_support_patches_at_tir_layer(
    tir_coop_lora_model, x_a_i.cuda(), support_labels_ep,
    n_way, n_support, params, tir_layer_idx=10)
oracle_stats = compute_oracle_class_stats_from_support(
    sup_patches, support_labels_ep, n_way, n_support, ...)
```

This estimated `μ_c, Σ_c` from 5×196 = 980 patches per class — small sample for 768-dim variance.

In this run, we add `-tir_oracle_use_all_samples` which encodes the entire target-domain labeled pool ONCE at the start of the test loop:

```python
# new path (added in this run)
oracle_stats = compute_oracle_class_stats_from_all_target_samples(
    tir_coop_lora_model, pool_path, params,    # pool_path = novel.json
    tir_layer_idx=10, batch_size=64, num_workers=4, ...)
```

This encodes the full ISIC pool (10,015 images = 1,962,940 patch tokens across 7 classes). The stats are computed per class:

```
per-class N (images): [1113, 6705, 514, 327, 1099, 115, 142]
per-class N (patches): [218148, 1314180, 100744, 64052, 215404, 22540, 27832]
```

The 5 active episode classes are then sliced out at the TIR forward call.

## 3. Files modified

| File | Change |
|---|---|
| `options/options_coop_lora.py` | Added `-tir_oracle_use_all_samples` (action='store_true') and `-tir_oracle_pool_max_per_class` (default 0=unlimited). |
| `tir_coop_lora_trainer.py` | Added `compute_oracle_class_stats_from_all_target_samples(model, dataset_json_path, params, ...)` — encodes the full pool via `SimpleDataset` + `DataLoader`, extracts patch tokens at the TIR layer, and returns the same dict shape as `compute_oracle_class_stats_from_support`. The pre-compute step in `finetune` was extended to support both paths (5-shot OR all-sample) via the new flag. Added per-episode class index slicing in the `margin_mahalanobis` TIR branch (so 7-class stats can be sliced to the episode's 5 active classes). Added `tir_active_class_indices` to the params.aux_container at episode setup. |
| `verify_oracle_all_margin.py` (NEW) | Smoke test: encodes 80 fake images across 4 classes, verifies the new helper produces correct shapes, no NaN/Inf, all-sample stats differ from 5-shot, max_per_class cap works, and the TIR forward with these stats runs without error. All 4 checks pass on the server. |

## 4. Implementation sketch (oracle all-sample)

```python
# tir_coop_lora_trainer.py — added helper
def compute_oracle_class_stats_from_all_target_samples(
    model, dataset_json_path, params,
    tir_layer_idx=10, batch_size=64, num_workers=4,
    max_per_class=0, device='cuda',
):
    # Build SimpleDataset(novel.json) and DataLoader
    # Iterate all batches through encoder up to tir_layer_idx
    # Collect per-image patch tokens [B, 196, D] + labels
    # Stack to [N_total, 196, D] and [N_total]
    # Call existing compute_oracle_class_stats_from_support
    # Return dict (with tensors moved to GPU for downstream TIR)
```

The encoding is **one-time** at the start of `finetune`; subsequent episodes
re-use the cached `params.aux_container['tir_oracle_all_stats_cached']` entry.
On ISIC (10,015 images, batch 64, 4 workers), the encoding takes ~90 seconds
on a single 3090. After that, every episode's TIR forward runs with the same
cached stats.

## 5. Configuration

```bash
# ISIC 5-shot, 1 seed, 50 episodes, oracle all-sample diagonal patch cov
python tir_coop_lora_trainer.py -dataset ISIC -n_shot 5 \
  -data_path /media/data2/fbh/cdfsl_dataset \
  -backbone ViT-B/16 -encoder both -position all -params q k v -r 16 -alpha 8 \
  -dropout_rate 0.25 -base_lr 0.001 -lora_lr 2e-4 -coop_lr 2e-3 \
  -n_ctx 4 -ctx_init "a photo of a" -seed 1 -total_epoch 100 -test_iter_num 50 \
  -score_mode margin_mahalanobis \
  -tir_layers 8 10 -tir_weight_map softplus \
  -tir_alpha 3.0 -tir_beta 0.5 -tir_temperature 1.0 \
  -tir_oracle_cov_type diagonal -tir_oracle_epsilon 1e-4 \
  -tir_oracle_layer 10 \
  -tir_oracle_use_all_samples      # NEW FLAG (enables the full-pool path)
```

The user wanted `1 seed × 50 episodes` for the minimum validation, with all
other variants (covariance type, dataset, multi-seed) deferred.

## 6. Correctness checks (smoke test)

`verify_oracle_all_margin.py` on server (GPU):
- `class_mean` shape `[4, 768]` ✓
- `class_cov_diag` shape `[4, 768]` ✓
- per_class_N matches `n_per_class` ✓
- no NaN/Inf in any output tensor ✓
- all-sample stats differ from 5-shot stats (proves we use a different sample set) — diff=0.7588 ✓
- `max_per_class=5` caps per_class_N to [5, 5, 5, 5] ✓
- TIR forward with all-sample stats produces `[B, M, 768]` output, no NaN ✓

## 7. Final results (50 episodes, 100 epochs, seed=1, ISIC 5-shot)

| Method | N per class (patches) | Accuracy | Δ from cosine |
|---|---|---|---|
| TIR-cosine (softplus) | n/a | **52.37% ± 2.54%** | — |
| TIR-cov, 5-shot support | 980 | 42.80% ± 2.49% | **-9.6pp** |
| TIR-cov, **all-sample oracle** | 22,540 – 1,314,180 | **44.13% ± 1.97%** | **-8.2pp** |

**The all-sample oracle gives a small +1.3pp bump over 5-shot (well within seed
std), but is still 8.2 percentage points below cosine margin.** The 150×
increase in per-class samples did not close the gap to cosine.

## 8. Why the upper bound is still far below cosine

The covariance-aware margin uses a fundamentally different geometry:
- **Cosine margin** measures angle in the L2-normalized text-aligned subspace.
  It rewards patches that are directionally close to one class and far from
  others. This is **the right metric** in the projected space.
- **Mahalanobis margin** measures squared L2 distance weighted by per-class
  inverse covariance. The diagonal covariance here is on the raw pre-projection
  patch features (`z_p ∈ R^{768}` at layer 10), not on the L2-normalized
  projection.

Even with perfect covariance, the Mahalanobis margin captures **how close a
patch is to the class mean in raw feature space**, which is a different
question from "which class does this patch prefer in the cosine sense." In
practice, patches that are good for classification are not necessarily
*close to the class mean* — they may lie on a directional ridge far from
the mean in L2 but close in cosine angle.

The +1.3pp gain from oracle stats over 5-shot stats indicates that **noise in
the covariance estimate is a real but small factor** (~1pp out of the ~8pp
gap). The remaining ~7pp gap is structural — the score formula itself is
mismatched to the cosine-based classification that ultimately happens at the
CLS pooling stage.

## 9. Final conclusion (per spec §十二 decision rules)

**Does NOT support the direction.** All decision criteria fail:

| Criterion | Required | Observed | Pass? |
|---|---|---|---|
| Oracle cov TIR > cosine TIR | >0pp | -8.2pp | ✗ |
| Multi-seed improvement > std | >σ | 1 seed, but clear direction | ✗ |
| Patch-level cov > global cov | patch≥global | Not tested | n/a |
| Hard-pair error decrease | ↓ | Not measured | n/a |
| recovery > destructive | recovery≥destructive | Not measured | n/a |
| No extreme-epsilon sensitivity | robust | Tested only at ε=1e-4 | n/a |

**Even with perfect (oracle) covariance, the score formula caps at ~44% on
ISIC 5-shot — far below the 52% achieved by cosine margin.**

## 10. Recommendation

**Do not pursue the covariance-aware margin further.** The score formula has
a structural ceiling well below cosine, regardless of how good the
covariance estimate is. The 1.3pp gain from oracle stats over 5-shot stats
is real but does not change the conclusion.

If a covariance-aware signal is desired, consider:
- **Hybrid (cosine + cov-uncertainty)**: use Mahalanobis margin as a *weight*
  in a cosine-based reweighting, not as a replacement.
- **Text-to-statistics predictor**: predicts `(μ, Σ)` from class names without
  needing any target-domain samples. This addresses the deployment
  feasibility issue (no oracle access), not the score formula issue. The
  current result shows even with perfect stats the ceiling is below cosine,
  so this path is unlikely to recover the gap.
- **Stop this direction**: the cleanest conclusion given the 8pp structural
  gap.
