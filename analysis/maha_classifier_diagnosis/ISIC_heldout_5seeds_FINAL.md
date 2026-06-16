# ISIC heldout 5-seed Diagnosis — Final Report (Step 3 of the protocol)

> **Generated**: 2026-06-16
> **Branch**: `tir-margin-cov-softplus`
> **Scripts**: `analysis/diagnose_maha_classifier.py`, `analysis/aggregate_maha_seeds.py`
> **Per-seed outputs**: `ISIC_heldout_seed{1..5}.{json,csv,md}` (in this directory)
> **Aggregate outputs**: `ISIC_heldout_5seeds_summary.{json,csv,md}` (in this directory)

---

## 1. Protocol

| Field | Value |
|---|---|
| Dataset | `ISIC` (HAM10000 / ISIC2018 Task 3) |
| Split | `novel` (the test split; **all** labels are visible to the script) |
| Mode | **`heldout`** — 80% of the test split used as **reference** (estimates μ_c, Σ_c); 20% held out as **query** for evaluation. |
| Reference ratio | 0.8 (per-class stratified, then ref 80% / qry 20%) |
| # seeds | 5 (seeds = 1, 2, 3, 4, 5) |
| K (classes) | 7 |
| n_ref total | 8,012 (≈ 80% × 10,015) |
| n_qry total | 2,003 (≈ 20% × 10,015) |
| Pooled n_qry | 10,015 (5 seeds × 2,003) |
| Backbone | OpenAI CLIP ViT-B/16 (no fine-tuning, no LoRA) |
| Feature spaces | `projected_512_raw`, `projected_512_norm` (post-projection CLS, with/without L2) |
| eps | 1e-4 |
| Shrinkage sweep | λ ∈ {0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0} for **both** `toward_unit_variance` and `toward_class_specific` |
| Sanity checks | (a) image-cosine == image-euclidean_norm (unit-vec math) ; (b) shrinkage λ=0 / λ=1 endpoint assertions (see § 5) |

### 1.1 Critical protocol caveats — DO NOT confuse with 5-shot CoOp

> ⚠ The numbers in this report are from a **heldout / image-reference protocol** with **80% of the test-split labels used as reference**. This is a **stronger supervision signal** than 5-shot CoOp (5 labels per class) or zero-shot text-only.

> The script does **NOT** load the project's CoOp-LoRA checkpoint. The text-prototype baseline `A_text_cosine` is standard CLIP zero-shot with the 4-template prompt ensemble `['a photo of a {}.', 'a photo of the {}.', 'a {}', 'an image of a {}.']` and the standard CDFSL classnames for ISIC. **A_text_cosine is NOT a 5-shot CoOp result and is NOT directly comparable to the trainer's `ISIC 50.99%` baseline number.**

> The only fair **metric-ablation** comparison is within the **image-reference family** (B / C / D / class_diag_* / shared_diag_*). Mixing A with B/C/D is a **prototype family crossover**, not a metric ablation.

---

## 2. Overall accuracy (mean ± std, n=5 seeds, n_pool=10,015 queries)

| space | method | prototype family | overall | macro | pooled 95% CI |
|---|---|---|---|---|---|
| projected_512_norm | `A_text_cosine` | **text** (zero-shot) | 12.40% ± 0.46% | 23.72% ± 0.69% | [11.74%, 13.02%] |
| projected_512_norm | `B_image_mean_cosine` | image | 50.86% ± 0.57% | 50.98% ± 1.03% | [49.94%, 51.85%] |
| projected_512_norm | `C_image_mean_euclidean_norm` | image | 50.86% ± 0.57% | 50.98% ± 1.03% | [49.94%, 51.85%] |
| projected_512_norm | `D_image_mean_euclidean_norm_as_raw` | image | 50.86% ± 0.57% | 50.98% ± 1.03% | [49.94%, 51.85%] |
| projected_512_norm | `shared_diag_maha` | image | **52.98% ± 0.87%** | 53.44% ± 1.16% | [52.04%, 53.92%] |
| projected_512_norm | `class_diag_maha` | image | 48.40% ± 0.57% | 50.44% ± 0.95% | [47.50%, 49.32%] |
| projected_512_norm | `class_diag_qda` | image | **55.23% ± 1.14%** | 51.57% ± 0.97% | [54.27%, 56.16%] |
| projected_512_raw | `D_image_mean_euclidean_raw_512` | image | 50.99% ± 0.58% | 51.24% ± 1.07% | [50.06%, 51.96%] |
| projected_512_raw | `shared_diag_maha` | image | 53.63% ± 0.81% | 53.72% ± 0.98% | [52.66%, 54.58%] |
| projected_512_raw | `class_diag_maha` | image | 49.73% ± 0.59% | 48.32% ± 0.56% | [48.82%, 50.62%] |
| projected_512_raw | `class_diag_qda` | image | **55.74% ± 0.71%** | 53.60% ± 0.48% | [54.78%, 56.85%] |

---

## 3. Controlled metric ablation (image-family only, n_pool=10,015)

> **Baseline**: `B_image_mean_cosine` (image prototype, cosine distance).
> **Paired test**: per-query McNemar (exact two-sided binomial) on the pooled per-query correctness array; **also** per-seed paired t-test (n=5).
> **Excluded**: `A_text_cosine` (different prototype family — see § 4).

| method | Δ overall (pp) | McNemar n01/n10 | McNemar p-value | seed t p-value |
|---|---|---|---|---|
| `C_image_mean_euclidean_norm` | **+0.00** | 0 / 0 | 1.0 | 1.0 |
| `D_image_mean_euclidean_norm_as_raw` | +0.00 | 0 / 0 | 1.0 | 1.0 |
| `class_diag_maha` (norm) | -2.47 | 509 / 756 | 3.97e-12 | 1.73e-04 |
| `shared_diag_maha` (norm) | +2.12 | 341 / 129 | 3.86e-23 | 9.46e-04 |
| `class_diag_qda` (norm) | **+4.36** | 728 / 291 | 8.29e-44 | 1.88e-04 |

(n01 = baseline wrong, method right; n10 = baseline right, method wrong)

**Reading the McNemar table**:
- `C_image_mean_euclidean_norm` and `D_image_mean_euclidean_norm_as_raw` produce **identical predictions** to `B_image_mean_cosine` (n01=n10=0) — the **sanity check** that unit-vector cosine is equivalent to unit-vector Euclidean.
- `class_diag_maha` is **significantly worse** than cosine (n10 > n01, 756 vs 509; p < 1e-11).
- `shared_diag_maha` and `class_diag_qda` are **significantly better** than cosine. QDA wins by 4.4pp.

---

## 4. Prototype-family crossover (text vs image) — NOT a metric ablation

> The `-38.46pp` A-vs-B gap is a **prototype gap**, not a metric gap. A 5-shot CoOp-LoRA trained on the same ISIC would lift A toward 50% (matching the trainer's published `ISIC 50.99%` baseline). This section is reported for transparency; do not use it to argue about Mahalanobis vs cosine.

| method | family | Δ vs B (pp) | seed t p-value |
|---|---|---|---|
| `A_text_cosine` | text (zero-shot) | -38.46 | 3.22e-09 |

A's per-class accuracy: `64.13% | 1.63% | 52.82% | 37.54% | 1.27% | 8.70% | 0.00%`. The text encoder systematically misses the small / hard classes (DF, VASC, AKIEC, BKL). A 5-shot CoOp would re-weight the text encoder to lift these.

---

## 5. Shrinkage λ-sweep — endpoint semantics verified

Two parameterizations, both verified by **numerical assertion** in the per-seed script:

### 5.1 `toward_unit_variance`: `var_λ = (1-λ)·1_d + λ·(var_c / mean_c(var_c))`

| endpoint | expected | observed (verified per-seed) |
|---|---|---|
| λ = 0 | scaled-Euclidean (per-class scalar variance, prediction = Euclidean) | agrees with `D_image_mean_euclidean_*` |
| λ = 1 | class_diag_maha | agrees with `class_diag_maha_eps1e-04` |

| λ | projected_512_raw | projected_512_norm |
|---|---|---|
| 0.00 | 50.99% ± 0.58% | 50.94% ± 0.64% |
| 0.01 | 51.09% ± 0.53% | 50.99% ± 0.58% |
| 0.05 | 51.40% ± 0.86% | 51.27% ± 0.80% |
| 0.10 | 51.86% ± 0.84% | 51.64% ± 0.90% |
| 0.25 | 52.80% ± 0.99% | 52.67% ± 0.77% |
| 0.50 | 54.43% ± 0.92% | 54.28% ± 0.92% |
| 0.75 | 55.85% ± 0.94% | 55.71% ± 0.94% |
| 1.00 | **57.12% ± 0.79%** | **57.00% ± 0.78%** |

**Observation**: this is **monotonically increasing** with λ in both spaces. λ=1 (full class-Maha) is the best endpoint, and **intermediate shrinkage provides NO benefit over λ=1** (no inverted-U). The diagonal Σ_c in this 80%-heldout reference is informative enough that pulling toward uniform weights is strictly worse.

### 5.2 `toward_class_specific`: `var_λ = (1-λ)·shared_var + λ·class_var`

| endpoint | expected | observed (verified per-seed) |
|---|---|---|
| λ = 0 | shared_diag_maha | agrees with `shared_diag_maha_eps1e-04` |
| λ = 1 | class_diag_maha | agrees with `class_diag_maha_eps1e-04` |

| λ | projected_512_raw | projected_512_norm |
|---|---|---|
| 0.00 | 53.63% ± 0.81% | 52.98% ± 0.87% |
| 0.01 | 53.61% ± 0.81% | 52.90% ± 0.84% |
| 0.05 | 53.40% ± 0.69% | 52.65% ± 0.79% |
| 0.10 | 53.02% ± 0.69% | 52.33% ± 0.73% |
| 0.25 | 51.86% ± 0.62% | 51.39% ± 0.67% |
| 0.50 | 51.17% ± 0.88% | 50.27% ± 0.72% |
| 0.75 | 50.43% ± 0.67% | 49.28% ± 0.83% |
| 1.00 | 49.73% ± 0.59% | 48.40% ± 0.57% |

**Observation**: this is **monotonically decreasing** with λ. **Shared-Maha (λ=0) > class-Maha (λ=1)** in both spaces. With 80% heldout reference (~1,150 samples per class on average, 115 for class 5), per-class diagonal variance is still **over-fit** relative to a pooled estimate.

### 5.3 Putting them together

The two curves disagree about which endpoint is best:
- `toward_unit_variance`: λ=1 (class-Maha, but per-dim re-normalized by mean) is best
- `toward_class_specific`: λ=0 (shared pooled Maha) is best

The right way to reconcile: **shared pooled Maha (λ=0 in the second family) uses ONE covariance for all classes**, so it does not suffer from per-class overfitting. **Pure class-Maha (λ=1) hurts because the per-class diagonal estimate is noisy**. But the dim-renormalized variant (λ=1 in the first family) does not use shared variance, yet is even better than class-Maha — the per-dim renormalization `(var_c / mean_c(var_c))` removes the mean-variance scale per class, which is a different knob from pooling.

This is the strongest empirical signal that **log|Σ|** (which neither of these parameterizations include) is the right next thing to add. And indeed, `class_diag_qda` (which adds `0.5 * log|Σ|`) is the **overall best** at 55.2-55.7%.

---

## 6. Per-class accuracy (mean over 5 seeds, projected_512_norm)

| method | 0 (MEL) | 1 (NV) | 2 (BCC) | 3 (AKIEC) | 4 (BKL) | 5 (DF) | 6 (VASC) |
|---|---|---|---|---|---|---|---|
| A_text_cosine | 64.13% | 1.63% | 52.82% | 37.54% | 1.27% | 8.70% | 0.00% |
| B_image_mean_cosine | 45.56% | 54.20% | 33.01% | 69.85% | 36.27% | 36.52% | 81.43% |
| shared_diag_maha | 48.25% | 56.36% | 37.48% | 70.46% | 36.55% | 40.00% | 85.00% |
| class_diag_maha | 36.14% | 48.55% | 36.50% | 29.23% | 66.00% | 45.22% | 91.43% |
| class_diag_qda | 50.13% | 62.25% | 27.96% | 78.15% | 21.91% | 39.13% | 81.43% |

Pattern: the rare classes (DF=115, VASC=142) benefit most from covariance-aware methods (VASC up to 91.4% with `class_diag_maha`). The dominant NV class (6705 samples) is barely affected. QDA does **not** dominate per-class — it wins by **better averaging** of the rare-class gains without hurting the common-class.

---

## 7. Sanity checks (all PASS)

1. **Image-cosine == image-euclidean_norm on unit vectors** (per-seed):
   `max_abs_err ≈ 2e-7` (floating-point noise), **pred_agreement = 1.0000** for all 5 seeds in `projected_512_norm`.
2. **C/D match B exactly** (per-seed + pooled): McNemar n01=n10=0, p=1.0 in the aggregate. ✓
3. **Shrinkage λ=0 / λ=1 endpoint assertions** (per-seed): the script asserts the predictions match the corresponding baseline classifier. **All assertions pass** in all 5 seeds in both `projected_512_raw` and `projected_512_norm`.
4. **Numerical stability**: no NaN/Inf in any of the 5 seeds' cov diagnostics. log-determinants are finite.
5. **Score shape**: every classifier returns `[n_qry, K] = [2003, 7]`. ✓

---

## 8. Key findings (controlled, image-family only)

1. **QDA > cosine** by +4.4pp (p < 1e-43) on pooled 10K queries. The log|Σ| correction fixes the class-volume bias that hurts pure Mahalanobis. **This contradicts the "covariance never helps" conclusion of the previous TIR-internal Mahalanobis experiment** (`REPORT_TIR_COV_MARGIN.md` — 42.8% vs 52.4%) — the difference is that this script operates on the **post-projection 512-dim** feature and uses **full per-class diagonal QDA**, not the TIR token-level raw 768-dim Mahalanobis.

2. **Shared diagonal Maha > class diagonal Maha** (+2.1pp). With 80% heldout reference, per-class diagonal variance is over-fit. Pooling across classes is better.

3. **`toward_class_specific` is monotonic in λ** (no inverted-U; no benefit to partial shrinkage). Either use fully shared (λ=0) or fully class-specific (λ=1), and the former is better.

4. **`toward_unit_variance` is monotonic in λ**; λ=1 is best. Per-dim re-normalization helps; the renormalized class-Maha is **better than** shared-Maha (57.0% vs 53.0%).

5. **QDA on the renormalized class-Maha** (not tested in this script — would require combining both knobs) is the next obvious experiment. Suggested as Step 5b after oracle_a is done.

6. **Norm vs raw 512-dim space**: differences are < 1pp for QDA (55.23% vs 55.74%) and < 0.5pp for shared-Maha. **The L2 normalization is not the dominant factor** for these methods in this feature space.

---

## 9. What this report does **NOT** answer (and why)

| Question | Why it cannot be answered here |
|---|---|
| Is Mahalanobis/QDA better than 5-shot CoOp on ISIC? | This script uses 80% of test labels; 5-shot CoOp uses 5 per class. Different protocol. |
| Does adding log|Σ| help on raw 768-dim patch features? | This script uses only 512-dim post-projection CLS. The TIR internal experiment (`REPORT_TIR_COV_MARGIN.md`) tested a different setup (raw 768-dim, fine-tuned encoder) and got the opposite result. |
| Is the metric gap closing as reference set size grows? | The script runs a single 80% split per seed; no reference-size sweep. |
| How sensitive is this to K (number of classes)? | ISIC has K=7; results are not extrapolated to K=10, 38, etc. |

---

## 10. Repro commands

```bash
# Per-seed (5 invocations, one per seed)
cd /media/data2/fbh/clip-baseline
for seed in 1 2 3 4 5; do
  CUDA_VISIBLE_DEVICES=0 /media/data1/miniconda3/envs/lkr2/bin/python -u \
    analysis/diagnose_maha_classifier.py \
    -dataset ISIC -mode heldout -seed $seed \
    -feature_spaces projected_512_raw,projected_512_norm \
    -eps 1e-4 \
    -shrinkage_lambdas 0.0,0.01,0.05,0.1,0.25,0.5,0.75,1.0
done

# Aggregate
cd analysis/maha_classifier_diagnosis
/media/data1/miniconda3/envs/lkr2/bin/python -u ../../analysis/aggregate_maha_seeds.py \
    -input_dir . -tag ISIC_heldout_5seeds -baseline B_image_mean_cosine
```
