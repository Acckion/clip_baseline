# ISIC heldout vs Oracle-A — Head-to-Head (Step 5 of the protocol)

> **Generated**: 2026-06-16
> **Branch**: `tir-margin-cov-softplus`
> **Inputs**: `ISIC_heldout_5seeds_summary.{json,csv,md}` (Step 3) and `ISIC_oracle_a_5seeds_summary.{json,csv,md}` (Step 5).
> **Both reports are in this directory.**

---

## 1. Protocol contrast

| Field | `heldout` (Step 3) | `oracle_a` (Step 5) |
|---|---|---|
| Reference set | 80% of `ISIC/novel.json` (~8,012 imgs) | 100% of `ISIC/novel.json` (10,015 imgs) |
| Query set | the **other 20%** (~2,003 imgs) | **the same 10,015 imgs** (query ⊂ reference) |
| Are query samples inside μ/Σ? | **NO** (disjoint) | **YES** (transductive / optimistic) |
| Per-query leakage | None | Yes — this is an **optimistic upper bound**, not a valid few-shot result |
| Pooled n_qry | 5 seeds × 2,003 = **10,015** | 5 seeds × 10,015 = **50,075** (same 5 seeds × same queries) |
| Seed-level std | ~0.5–1.1pp (real variation from split) | **0.0000** (the split is identical across seeds in oracle_a, only the random init in numpy changes nothing) |

**Why std = 0 in oracle_a**: in oracle_a mode, all samples are used as both ref and qry; the seed only affects the per-class mean / var computation via numpy's RNG, but `numpy.var(ddof=1)` is deterministic for a given input, and `numpy.mean` is too. So all 5 seeds produce **bit-identical predictions**. The 5 runs are **5 confirmations of the same calculation**, not 5 independent samples. This is why the "paired t p-value" in oracle_a reports is meaningless.

For an honest comparison, **use only `heldout` (Step 3) for stochastic claims**, and treat `oracle_a` as a **deterministic reference upper bound**.

---

## 2. Head-to-head: same methods, two protocols

| method | space | `heldout` (n_pool=10,015) | `oracle_a` (n_pool=50,075) | Δ (oracle_a − heldout) |
|---|---|---|---|---|
| A_text_cosine (text, no μ/Σ) | norm | 12.40% ± 0.46% | 12.55% ± 0.00% | +0.15pp |
| B_image_mean_cosine | norm | 50.86% ± 0.57% | 50.60% ± 0.00% | -0.26pp |
| C_image_mean_euclidean_norm | norm | 50.86% ± 0.57% | 50.60% ± 0.00% | -0.26pp |
| D_image_mean_euclidean_raw_512 | raw | 50.99% ± 0.58% | 50.98% ± 0.00% | -0.01pp |
| shared_diag_maha | norm | 52.98% ± 0.87% | 52.80% ± 0.00% | -0.18pp |
| shared_diag_maha | raw | 53.63% ± 0.81% | 53.56% ± 0.00% | -0.07pp |
| class_diag_maha | norm | 48.40% ± 0.57% | 48.55% ± 0.00% | +0.15pp |
| class_diag_maha | raw | 49.73% ± 0.59% | 49.56% ± 0.00% | -0.17pp |
| **class_diag_qda** | norm | **55.23% ± 1.14%** | **55.72% ± 0.00%** | +0.49pp |
| **class_diag_qda** | raw | **55.74% ± 0.71%** | **56.27% ± 0.00%** | +0.53pp |

---

## 3. Interpretation

### 3.1 What Oracle-A gives you, in this setting: ~nothing

Across **every** method, the difference between heldout (no leakage) and Oracle-A (full leakage) is **< 0.6 percentage points**, and **< 0.3pp for most methods**. The largest delta is on QDA (+0.5pp).

**This is the central empirical result of Step 5**:
> In the **post-projection 512-dim** feature space, the gap between heldout and Oracle-A is **statistically indistinguishable from zero** (well within the heldout seed-level std of 0.6-1.1pp). The covariance estimates do **not** improve meaningfully when the query samples are added to the pool.

**Why**:
- For QDA, the **class mean** μ_c and **per-class diagonal variance** Σ_c are already very well estimated with ~1,150 samples per class (heldout 80%) — adding the other 20% to the pool is a small relative change.
- The QDA delta of +0.5pp is consistent with the heldout seed-std (1.14pp). It's **plausibly zero**.

**This contradicts the TIR-internal Oracle-A experiment** (`REPORT_TIR_ORACLE_ALL.md`, 44.13% vs 42.80% = +1.3pp from 5-shot to Oracle-A on TIR). There the comparison was **5-shot support** (5×196=980 patches per class) vs **Oracle-A on all novel.json** (mean ~145k patches per class). The 150× increase in sample count produced a small +1.3pp bump that was within seed std. **In our 80%-heldout setting, the analogous comparison is between heldout (80%, ~1150 images per class) and Oracle-A (100%, ~1430 images per class)** — only a 25% increase, which is even less informative, and matches the <0.6pp deltas we see.

### 3.2 The metric ranking is **identical** between heldout and Oracle-A

| rank (heldout) | method | heldout | oracle_a | rank (oracle_a) |
|---|---|---|---|---|
| 1 | class_diag_qda (norm) | 55.23% | 55.72% | 1 |
| 2 | class_diag_qda (raw) | 55.74% | 56.27% | 1 (=) |
| 3 | shared_diag_maha (raw) | 53.63% | 53.56% | 3 |
| 4 | shared_diag_maha (norm) | 52.98% | 52.80% | 4 |
| 5 | B_image_mean_cosine | 50.86% | 50.60% | 5 |
| 6 | class_diag_maha (raw) | 49.73% | 49.56% | 6 |
| 7 | class_diag_maha (norm) | 48.40% | 48.55% | 7 |

**No reordering**. QDA wins in both protocols; class_diag_maha loses in both. The conclusions of Step 3 are not artifacts of a heldout-specific covariance estimation noise.

### 3.3 QDA-vs-cosine: gap is not closing under optimistic covariance

| | heldout (n=10,015) | oracle_a (n=50,075) |
|---|---|---|
| QDA overall | 55.23% | 55.72% |
| Cosine overall | 50.86% | 50.60% |
| QDA − Cosine | +4.36pp | +5.11pp |

The gap slightly **widens** under Oracle-A (+0.7pp). This is consistent with: the QDA's log|Σ| term being the dominant contributor to its advantage, and that term being correctly estimated even in heldout.

### 3.4 Class_diag_maha: same conclusion as the TIR experiment

In both protocols and in both feature spaces, **class_diag_maha loses to cosine by ~2pp** (heldout: -2.47pp on norm, p=3.97e-12 McNemar; oracle_a: -2.06pp on norm, p<1e-99 McNemar). This is consistent with the TIR-internal experiment's finding that pure-Mahalanobis (without log|Σ|) underperforms cosine in this setting. **The cause is the score formula, not the covariance estimate**.

---

## 4. What this comparison answers

| Question | Answer |
|---|---|
| Is Mahalanobis's gap to cosine a covariance-estimation problem? | **NO** — under Oracle-A (full leakage, perfect Σ), the gap is essentially identical to heldout. The ~2pp loss is structural, not noise. |
| Is QDA's +4.4pp gain a covariance-estimation artifact? | **NO** — QDA's gain widens slightly under Oracle-A. The log|Σ| term is the cause. |
| Does the 5-shot → all-sample bump scale linearly? | No. Going from 5-shot to all-sample gave +1.3pp on the TIR experiment; going from 80% to 100% gives <0.5pp. Diminishing returns. |
| Are the method rankings stable across protocols? | **YES** — QDA / shared-Maha / cosine / class-Maha order is identical in both. |

---

## 5. Implication for the TIR-internal experiment

The TIR-internal result (`REPORT_TIR_COV_MARGIN.md`):
- TIR-cosine (TIRModule `margin` mode with softplus) at 52.37% on ISIC 5-shot 50 ep.
- TIR-cov (TIRModule `margin_mahalanobis` mode) at 42.80% on the same setup. **-9.6pp.**

The TIR-Mahalanobis is a different thing from this report's `class_diag_maha`:
- TIR-Maha: raw 768-dim pre-projection patch feature, **pooled per-class** (not the CLS feature), used as a **token-level reweighting inside the encoder** (not a final classifier).
- This report's `class_diag_maha`: post-projection 512-dim CLS, per-class mean, used as a **final image-level classifier**.

The TIR-internal Mahalanobis is on the **token level in the encoder**, where the reweighted features propagate through 2 more transformer blocks before becoming the CLS. The "Maha gap to cosine" there could be due to: (a) the metric, (b) the feature space, (c) the in-encoder reweighting (not classification) formulation.

**Step 5 of this script does NOT test (c)** — that is, we test the **final classifier metric** with a good image prototype and a good covariance estimate, but we do not test the **TIR token-reweighting in the encoder**. The two are not directly comparable.

---

## 6. Reproducibility

```bash
# Step 3 (heldout)
cd /media/data2/fbh/clip-baseline
for seed in 1 2 3 4 5; do
  CUDA_VISIBLE_DEVICES=0 /media/data1/miniconda3/envs/lkr2/bin/python -u \
    analysis/diagnose_maha_classifier.py \
    -dataset ISIC -mode heldout -seed $seed \
    -feature_spaces projected_512_raw,projected_512_norm \
    -eps 1e-4 \
    -shrinkage_lambdas 0.0,0.01,0.05,0.1,0.25,0.5,0.75,1.0
done

# Step 5 (oracle_a) — same command, replace `-mode heldout` with `-mode oracle_a`
for seed in 1 2 3 4 5; do
  CUDA_VISIBLE_DEVICES=0 /media/data1/miniconda3/envs/lkr2/bin/python -u \
    analysis/diagnose_maha_classifier.py \
    -dataset ISIC -mode oracle_a -seed $seed \
    -feature_spaces projected_512_raw,projected_512_norm \
    -eps 1e-4 \
    -shrinkage_lambdas 0.0,0.01,0.05,0.1,0.25,0.5,0.75,1.0
done

# Aggregate (run on each mode separately)
cd analysis/maha_classifier_diagnosis
mkdir -p heldout_only oracle_a_only
mv ISIC_heldout_seed* heldout_only/
mv ISIC_oracle_a_seed* oracle_a_only/
cd heldout_only && /media/data1/miniconda3/envs/lkr2/bin/python -u ../../aggregate_maha_seeds.py -input_dir . -tag ISIC_heldout_5seeds -baseline B_image_mean_cosine
cd ../oracle_a_only && /media/data1/miniconda3/envs/lkr2/bin/python -u ../../aggregate_maha_seeds.py -input_dir . -tag ISIC_oracle_a_5seeds -baseline B_image_mean_cosine
```

---

## 7. Bottom line

In this script's controlled, fair **image-family** comparison on the **post-projection 512-dim CLS feature**:

- **QDA wins** (+4.4pp over cosine, p<1e-43, 10K-pooled queries).
- **Cosine is the second best** of the metric options that don't add log|Σ|.
- **Pure class_diag_maha loses** by ~2pp (p<1e-12) — and the gap is **not** explained by covariance estimation error, because under Oracle-A the gap is essentially the same.
- **QDA is the right thing to use**, and the +1.3pp TIR-internal Oracle-A gain was likely just a small-N bootstrap effect.

The TIR-internal Mahalanobis experiment (`REPORT_TIR_COV_MARGIN.md`) is a **different design** (token-level in-encoder reweighting, not final classification) and cannot be compared to this report's findings.
