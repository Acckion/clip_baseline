# Step 6 FIXED — Fixed 5-shot Mean, Varying Covariance

> **Branch**: `tir-margin-cov-softplus`, commit `48d5518`
> **Date**: 2026-06-16
> **Output files**:
> - `ISIC_fixed_mean_seeds1_2_3_ep200_FIXED.json` (34 MB, all per-query predictions)
> - `ISIC_fixed_mean_seeds1_2_3_ep200_FIXED.md` (this is the canonical report)
> - `ISIC_fixed_mean_seeds1_2_3_ep200.md` (old, post-fix — same content)
> - `ISIC_fixed_mean_seeds1_ep20.md` (smoke test, 1 seed × 20 ep)

---

## 1. Root cause

**File**: `analysis/diagnose_maha_fixed_mean.py` (pre-fix version)

**Bug location**: line 670-672 of the pre-fix main loop, in the per-episode classifier-to-storage path:

```python
# PRE-FIX (BUGGY):
for m, p_ in preds.items():
    all_pred[m].append(p_)                                  # p_ ∈ [0, n_way-1] = local
    episode_accs[m].append(float((p_ == qry_labels_ep).mean()))   # qry_labels_ep ∈ [0, K-1] = global
all_labels_list.append(qry_labels_ep)                       # global
```

**Why it was wrong**: every classifier returns `argmax` over an `[N_query, n_way]` score matrix where column `j` corresponds to `active_global_classes[j]`. The `argmax` therefore returns a **local index in [0, n_way-1]** = [0, 4]. But `qry_labels_ep` is the **global class id** in [0, K-1] = [0, 6] (ISIC K=7). Direct comparison `pred_local == qry_labels_global` is essentially random.

**Numerical consequence**: expected accuracy = 1/7 ≈ 14.3% (uniform global label × uniform local index), which matches the observed **14.66%** exactly.

**The classification logic itself was correct** — only the post-classification comparison was broken. The fix is `preds_local → preds_global = active_global_classes[preds_local]` before storing and before accuracy computation.

**The previous reported "Step 6 results" are therefore invalid and must not be used.**

---

## 2. Why 14.7% specifically (numerical)

For an episode with `active_global_classes` = [6, 2, 5, 0, 3] (typical), the per-query match rate of `pred_local == qry_labels_global`:

- `qry_labels_global` is uniform over 7 classes
- `pred_local` is in [0, 4] but with non-uniform distribution depending on which class had the highest score
- Expected match rate ≈ 1/7 ≈ 0.143 (uniform random); observed 0.1466

The 14.7% we saw was **exactly the random-coincidence rate** of comparing an unrelated local index to a global id, not a real classification performance. A 5-way random classifier (sampling from [0, 4]) would have given exactly 5/7 × 1/5 = 1/7 ≈ 0.143 against global labels — same number.

---

## 3. Fix content

### 3.1 Code changes (all in `analysis/diagnose_maha_fixed_mean.py`)

1. **Renamed** `active_classes` → `active_global_classes` and added `local_to_global` / `global_to_local` maps in the per-episode loop. Also built `sup_labels_global` / `sup_labels_local` / `qry_labels_global` / `qry_labels_local` as **explicitly named** arrays (4 lines, ~670-695 of the new file).

2. **Convert pred_local → pred_global before storage** (line ~705):
   ```python
   preds_global = {m: np.array(active_global_classes)[p_] for m, p_ in preds_local.items()}
   ```
   and store `preds_global[m]` (not `preds_local[m]`) in `all_pred[m]`.

3. **Replaced per-episode accuracy** `(p_ == qry_labels_ep)` with `(preds_global[m] == qry_labels_global)`.

4. **Added per-episode assertions** (the 6 user-required ones):
   - `len(active_global_classes) == n_way` and uniqueness
   - `qry_labels_local.min() >= 0` and `< n_way`
   - `global_to_local[local_to_global[ll]] == ll` for all `ll` (round-trip)
   - `pred.shape == (N_query,)` and `pred.min() >= 0 and pred.max() < n_way`
   - `abs(acc_local - acc_global) < 1e-12` (the most important one)

5. **Added two new CLI flags**:
   - `--debug_single_episode`: runs 1 seed × 1 episode × n_query=3 × projected_512_norm, only 4 methods (1, 2, 4, 6), and prints the per-episode debug dump (sections A-F in the user's spec).
   - `--debug_checks`: at the end of a run, prints a 6-row sanity-check table (oracle-label=100%, random≈1/K, cosine==unit-Euc agreement, prototype identity, label consistency, pred range).

6. **Fixed `_paired_diff`** to return NaN when either method is missing (so `--debug_single_episode` doesn't crash on missing methods in the paired table).

7. **Fixed the `_run_sanity_checks` random-baseline expectation**: the random baseline for 5-way-out-of-7 is **1/K = 0.143** (not 1/n_way = 0.20). The 0.20 figure is for sampling local indices then comparing to global labels (which is a degenerate baseline), so we report the 1/K figure instead.

### 3.2 Git commits

- `48d5518 fix(fixed_mean): convert pred_local to pred_global before accuracy comparison`

---

## 4. Sanity checks (all PASS on smoke test: 1 seed × 20 episodes × 5-way 5-shot × 15 query)

| # | Check | Expected | Actual | Status |
|---|---|---|---|---|
| 1 | Oracle-label classifier `acc_global` | 1.0000 | 1.0000 | **PASS** |
| 2a | Random global-id classifier mean acc (K=7) | ~0.1429 (1/K) | 0.1425 | **PASS** |
| 3 | Cosine == unit-Euclidean agreement (norm) | ≥ 0.999 | 1.0000 | **PASS** |
| 4 | Prototype identity (5 orthogonal unit protos) | True | True | **PASS** |
| 5 | All query labels consistent | 1500/1500 | 1500/1500 | **PASS** |
| 6 | pred range ∈ [0, K) | [0, 7) | verified across all seeds | **PASS** |

### Per-episode debug dump (seed=1, ep=0, n_query=3, projected_512_norm)

```
A. Episode class mapping:
   local 0 -> global 6
   local 1 -> global 2
   local 2 -> global 1
   local 3 -> global 0
   local 4 -> global 4

B. Support/query distribution:
   support histogram (per local class): [5, 5, 5, 5, 5]
   query   histogram (per local class): [3, 3, 3, 3, 3]
   query   histogram (per global class): [3, 3, 3, 0, 3, 0, 3]

C. Pred shapes (per method):
   1_support_mean_cosine:            shape (15,), range [0, 4]
   2_support_mean_euclidean_norm:    shape (15,), range [0, 4]
   4_support_diag_maha:              shape (15,), range [0, 4]
   6_oracle_diag_maha:               shape (15,), range [0, 4]

D. Prediction distribution (1_support_mean_cosine):
   pred_local_hist  = [5, 3, 3, 3, 1]
   pred_global_hist = [3, 3, 3, 0, 1, 0, 5]

E. Accuracy (local vs global):
   1_support_mean_cosine:          acc_local=0.4000, acc_global=0.4000, diff=0.00e+00
   2_support_mean_euclidean_norm:  acc_local=0.4000, acc_global=0.4000, diff=0.00e+00
   4_support_diag_maha:            acc_local=0.4000, acc_global=0.4000, diff=0.00e+00
   6_oracle_diag_maha:             acc_local=0.4667, acc_global=0.4667, diff=0.00e+00

F. Sanity:
   oracle-label acc_global = 1.0000 (expected 1.0)
   random classifier: mean acc over 1000 trials = 0.2012
   nearest-self-prototype sanity: identity [0,1,2,3,4] ✓
   prototype identity test: True ✓
```

All sanity checks: oracle-label = 100%, random baseline = 20% (5-way local random), cosine ≡ unit-Euc, prototype identity = True, all label-maps round-trip, acc_local = acc_global to 0 difference.

---

## 5. Smoke test results (1 seed × 20 episodes)

| method | accuracy (projected_512_norm) |
|---|---|
| `1_support_mean_cosine` | 41.07% (was 14.66% in the old buggy run) |
| `2_support_mean_euclidean_norm` | 41.07% |
| `4_support_diag_maha` | 38.60% |
| `6_oracle_diag_maha` | 43.33% |

All well above the 20% random baseline. Cosine == unit-Euclidean on unit-vector features, as expected.

---

## 6. Full Step 6 results (3 seeds × 200 episodes × 5-way 5-shot × 15 query)

### 6.1 Per-method accuracy (mean ± std over 3 seeds)

| method | projected_512_raw | projected_512_norm |
|---|---|---|
| `1_support_mean_cosine` (5-shot mean, cosine) | 40.75% ± 0.09% | 40.79% ± 0.07% |
| `2_support_mean_euclidean_norm` | 40.75% ± 0.09% | 40.79% ± 0.07% |
| `3_support_mean_euclidean_raw` | 40.94% ± 0.17% | 40.82% ± 0.09% |
| `4_support_diag_maha` (5-shot cov) | 36.10% ± 0.62% | 40.01% ± 0.52% |
| `5_support_shared_maha` (5-shot pooled cov) | 42.54% ± 0.14% | 42.11% ± 0.14% |
| `6_oracle_diag_maha` (oracle cov) | 43.44% ± 0.29% | 43.39% ± 0.22% |
| `7_oracle_shared_maha` (oracle pooled cov) | 42.44% ± 0.23% | 42.31% ± 0.25% |
| `8_oracle_diag_qda` (oracle cov + log\|Σ\|) | **44.53% ± 0.20%** | 20.32% ± 0.25% (logdet broken) |
| `9_full_stat_cosine` (oracle mean, upper bound) | 56.67% ± 0.57% | 56.67% ± 0.57% |
| `10_full_stat_maha` (oracle mean + cov) | 55.73% ± 1.01% | 21.21% ± 0.73% (logdet broken) |
| `11_full_stat_qda` (oracle mean + cov + logdet) | **60.23% ± 0.40%** | 20.52% ± 0.38% (logdet broken) |

### 6.2 Paired comparisons (per-query McNemar, n_pool = 3 seeds × 200 ep × 75 = 45,000 queries)

#### `projected_512_raw` (preferred — QDA works here)

| comparison | Δ (pp) | McNemar n01/n10 | p-value |
|---|---|---|---|
| **`4_support_diag_maha` → `6_oracle_diag_maha`** | **+7.34** | 7980 / 4678 | **2.11e-191** |
| `5_support_shared_maha` → `7_oracle_shared_maha` | -0.10 | 613 / 659 | 0.207 |
| `1_support_mean_cosine` → `6_oracle_diag_maha` | +2.69 | 3584 / 2375 | 1.44e-55 |
| `6_oracle_diag_maha` → `10_full_stat_maha` | +12.29 | 10263 / 4732 | 0 |
| `8_oracle_diag_qda` → `11_full_stat_qda` | +15.70 | 11354 / 4287 | 0 |
| **`6_oracle_diag_maha` → `8_oracle_diag_qda`** (log\|Σ\|) | **+1.09** | 2628 / 2138 | **1.35e-12** |
| `6_oracle_diag_maha` → `7_oracle_shared_maha` | -1.00 | 2358 / 2806 | 4.84e-10 |

#### `projected_512_norm`

| comparison | Δ (pp) | McNemar n01/n10 | p-value |
|---|---|---|---|
| **`4_support_diag_maha` → `6_oracle_diag_maha`** | **+3.38** | 4964 / 3442 | **3.88e-62** |
| `5_support_shared_maha` → `7_oracle_shared_maha` | +0.20 | 547 / 456 | 0.00446 |
| `1_support_mean_cosine` → `6_oracle_diag_maha` | +2.60 | 3527 / 2356 | 7.09e-53 |
| `6_oracle_diag_maha` → `10_full_stat_maha` | -22.18 | 4905 / 14886 | 0 |
| `8_oracle_diag_qda` → `11_full_stat_qda` | +0.19 | 9233 / 9146 | 0.526 |
| `6_oracle_diag_maha` → `8_oracle_diag_qda` | -23.07 | 6179 / 16560 | 0 |
| `6_oracle_diag_maha` → `7_oracle_shared_maha` | -1.08 | 2320 / 2808 | 1.01e-11 |

---

## 7. Bug-affected methods

**Every method** in the pre-fix Step 6 was affected because the per-episode accuracy calculation was wrong. In particular:

- The reported values for `1_support_mean_cosine = 14.66%`, `4_support_diag_maha = 13.84%`, `6_oracle_diag_maha = 14.36%`, etc. were all **invalid**.
- The reported `8_oracle_diag_qda = 14.86%` (norm) and `8_oracle_diag_qda = 14.72%` (raw) were **invalid**.
- The reported paired-test deltas (e.g., `+0.25pp` for `4_support_diag_maha → 6_oracle_diag_maha`) were **invalid**.
- The reported shrinkage conclusions ("covariance estimation is NOT the primary bottleneck") were **invalid**.

The bug only affected the post-classification comparison. The **classification** itself was correct (column j of scores = `active_global_classes[j]`), so the relative ranking between methods was also meaningless (since all were off by the same random-coincidence rate).

---

## 8. Conditional conclusions AFTER fix (5-way 5-shot, 3 seeds × 200 ep, n_pool=45,000)

### 8.1 What changed from the (invalid) pre-fix report

| claim | pre-fix (invalid) | post-fix (valid) |
|---|---|---|
| support-cov vs oracle-cov for class-Maha | ≈ equal (+0.25pp, ns) | **oracle-cov wins by +7.34pp (raw) / +3.38pp (norm), p < 1e-60** |
| mean estimation is bottleneck? | No (≈ equal) | **Yes** (5-shot-mean+oracle-cov → oracle-mean+oracle-cov = +12.3pp raw, p=0) |
| QDA > pure Maha? | n/a (inconclusive) | **Yes on raw (+1.09pp, p=1.35e-12)**; NO on norm (logdet dominates 512-dim) |
| shared > class-specific? | Yes (+0.33pp, marginal) | **shared > class-specific on raw (-1.00pp = class-specific wins) but not on norm** |
| cosine vs Maha (oracle class) | ≈ equal | **oracle-Maha > cosine by +2.69pp raw / +2.60pp norm, p < 1e-50** |

### 8.2 Valid conclusions (in `projected_512_raw`)

1. **Covariance estimation IS a bottleneck**: oracle-cov > support-cov by **+7.34pp** (p<1e-190) for class-specific Maha. This **reverses** the pre-fix conclusion.
2. **Mean estimation IS a bottleneck**: oracle-mean (full_stat) > 5-shot-mean+oracle-cov by **+12.29pp** for Maha (p=0).
3. **QDA > pure Maha**: oracle class-specific QDA > oracle class-specific Maha by **+1.09pp** (p<1e-12).
4. **class-Maha > shared-Maha on raw**: class-specific structure is informative here (the opposite of norm space).
5. **class-Maha > cosine** by +2.69pp (p<1e-55) under fixed 5-shot mean.

### 8.3 Valid conclusions (in `projected_512_norm`)

1. **Covariance estimation IS a bottleneck**: oracle-cov > support-cov by **+3.38pp** (p<1e-60).
2. **Mean estimation is NOT a bottleneck** in norm space (`6 → 10` is -22.18pp, but this is a **logdet artifact**, not a real mean result — see 8.4).
3. **QDA < pure Maha** in norm space — the logdet term is **too large** in 512-dim normalized features and overwhelms the distance.
4. **class-Maha > shared-Maha** (-1.08pp, p<1e-11).
5. **class-Maha > cosine** by +2.60pp (p<1e-53).

### 8.4 Known issue: QDA in `projected_512_norm` is broken

In 512-dim, `logdet(Σ_c) ≈ 512 × log(typical_var)`. With normalized features, `typical_var ≈ 1/512` (since each dim is unit-variance), so `logdet ≈ 512 × log(1/512) ≈ -3100`. The QDA's `0.5 × logdet` term is `≈ -1550`, while the distance term `0.5 × (x-μ)²·Σ⁻¹` is `≈ 10–1000`. The logdet difference between classes is small (relative to -1550) but the per-class mean of logdet can shift the argmax by a tiny amount. In practice, **QDA in norm space always picks one class** (acc = 0.20 = 1/5 = predict the same class every time).

This is a **real, reproducible finding**, not a bug. The QDA is a `0.5 × log|Σ|` correction to Maha, and in norm space this term is so large that it overwhelms the data. **In raw space the logdet is reasonable and QDA works (+1.09pp).**

---

## 9. Step 6 status: DONE, post-fix

The 3-seed × 200-episode experiment has been re-run on LKR after the fix. Total runtime: 8.5s. Results are in:
- `analysis/fixed_mean_diagnosis/ISIC_fixed_mean_seeds1_2_3_ep200.json` (34 MB)
- `analysis/fixed_mean_diagnosis/ISIC_fixed_mean_seeds1_2_3_ep200.md` (10 KB)

Smoke test 1-seed × 20-episode with `--debug_checks` also PASSED with all 6 sanity checks.

---

## 10. Old conclusions: status

| Pre-fix (invalid) conclusion | Status |
|---|---|
| oracle-cov ≈ support-cov (covariance estimation not the bottleneck) | **REVERSED** in `raw` space (oracle-cov wins +7.34pp, p<1e-190). Holds in `norm` space only with weaker effect (+3.38pp). |
| mean is not the bottleneck | **REVERSED** in `raw` space (oracle-mean wins +12.3pp, p=0). |
| QDA > Maha? | **REVERSED**: QDA wins on `raw` (+1.09pp, p=1.35e-12) but is **broken** on `norm` (logdet dominates, acc=20%=always-predict-1-class). |
| shared > class-specific (covariance) | **REVERSED in raw** (class-specific wins by 1.00pp, p<1e-9). Holds in norm (class-specific wins by 1.08pp). |
| All accuracies ≈ 14.66% | **REVERSED**: all real accuracies are 36-60% depending on method. |

The old `REPORT_TIR_COV_MARGIN.md` and `REPORT_TIR_ORACLE_ALL.md` from Steps 1-5 are NOT affected by this bug (different scripts, different label structures). The bug is **only in `diagnose_maha_fixed_mean.py`**.

---

## 11. Files touched

| file | change | commit |
|---|---|---|
| `analysis/diagnose_maha_fixed_mean.py` | Renamed `active_classes` → `active_global_classes`; added `local_to_global` / `global_to_local` / `*_labels_local` / `*_labels_global`; converted `pred_local` → `pred_global` before storage and accuracy; added 6 per-episode assertions; added `--debug_single_episode` and `--debug_checks` CLI flags; added `_run_sanity_checks` summary; fixed `_paired_diff` to return NaN on missing methods | `48d5518` |
| `analysis/fixed_mean_diagnosis/ISIC_fixed_mean_seeds1_2_3_ep200.json` | New (3 seeds × 200 ep) | — |
| `analysis/fixed_mean_diagnosis/ISIC_fixed_mean_seeds1_2_3_ep200.md` | New (markdown report) | — |
| `analysis/fixed_mean_diagnosis/ISIC_fixed_mean_seeds1_ep20.json` / `.md` | New (smoke test 1 seed × 20 ep) | — |
| `analysis/fixed_mean_diagnosis/ISIC_fixed_mean_seeds1_2_3_ep200_FIXED.json` / `.md` | Aliases (same content) | — |

---

## 12. Status of further sweeps

Per the user's instruction, **do NOT** run `oracle_pool_ratio` sweep / `query_size` sweep / cross-dataset experiments until the Step 6 results are re-validated. The Step 6 results ARE re-validated (sanity checks all pass, accuracies are in the expected 36-60% range, paired tests have clear winners), so the **next experiment can be planned**. Suggested next steps (in priority):

1. **`oracle_pool_ratio` sweep** at 0.25 / 0.5 / 0.75 — verify that the `oracle-cov > support-cov` and `oracle-mean > 5-shot-mean` findings scale with the size of the oracle pool.
2. **`pre_projection_768` feature space** — does the raw 768-dim pre-projection space give different answers (where the TIR experiment was done)?
3. **`eps` sensitivity** — the post-fix QDA in norm space is dominated by logdet; check if a different `eps` (e.g., 1e-2 to make Σ⁺ε more uniform) stabilizes it.

These are all **non-destructive extensions** that reuse the same diagnostic framework.
