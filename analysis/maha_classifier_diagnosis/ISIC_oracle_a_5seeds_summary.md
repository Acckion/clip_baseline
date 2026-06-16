# Multi-seed summary — ISIC_oracle_a_5seeds

- **# seeds**: 5 (seeds = [1, 2, 3, 4, 5])
- **Baseline method for paired test**: `B_image_mean_cosine`
- **# classes K**: 7
- **Protocol note**: this is a heldout / oracle protocol — image-reference prototype classifier with 80% of target-domain labels as reference. NOT comparable to 5-shot CoOp.

## Overall accuracy (mean ± std over seeds)

| space | method | n_seeds | overall | macro | balanced | pooled bootstrap 95% CI |
|---|---|---|---|---|---|---|
| projected_512_norm | `A_text_cosine` | 5 | 12.55% ± 0.00% | 23.34% ± 0.00% | 23.34% ± 0.00% | [12.26%, 12.85%] (n_pool=50075) |
| projected_512_norm | `B_image_mean_cosine` | 5 | 50.60% ± 0.00% | 50.47% ± 0.00% | 50.47% ± 0.00% | [50.18%, 51.04%] (n_pool=50075) |
| projected_512_norm | `C_image_mean_euclidean_norm` | 5 | 50.60% ± 0.00% | 50.47% ± 0.00% | 50.47% ± 0.00% | [50.18%, 51.04%] (n_pool=50075) |
| projected_512_norm | `D_image_mean_euclidean_norm_as_raw` | 5 | 50.60% ± 0.00% | 50.47% ± 0.00% | 50.47% ± 0.00% | [50.18%, 51.04%] (n_pool=50075) |
| projected_512_norm | `class_diag_maha_eps0.0001` | 5 | 48.55% ± 0.00% | 52.25% ± 0.00% | 52.25% ± 0.00% | [48.12%, 48.99%] (n_pool=50075) |
| projected_512_norm | `class_diag_qda_eps0.0001` | 5 | 55.72% ± 0.00% | 53.06% ± 0.00% | 53.06% ± 0.00% | [55.28%, 56.15%] (n_pool=50075) |
| projected_512_norm | `shared_diag_maha_eps0.0001` | 5 | 52.80% ± 0.00% | 52.68% ± 0.00% | 52.68% ± 0.00% | [52.36%, 53.23%] (n_pool=50075) |
| projected_512_raw | `D_image_mean_euclidean_raw_512` | 5 | 50.98% ± 0.00% | 51.02% ± 0.00% | 51.02% ± 0.00% | [50.54%, 51.43%] (n_pool=50075) |
| projected_512_raw | `class_diag_maha_eps0.0001` | 5 | 49.56% ± 0.00% | 50.13% ± 0.00% | 50.13% ± 0.00% | [49.11%, 50.01%] (n_pool=50075) |
| projected_512_raw | `class_diag_qda_eps0.0001` | 5 | 56.27% ± 0.00% | 56.25% ± 0.00% | 56.25% ± 0.00% | [55.83%, 56.70%] (n_pool=50075) |
| projected_512_raw | `shared_diag_maha_eps0.0001` | 5 | 53.56% ± 0.00% | 53.66% ± 0.00% | 53.66% ± 0.00% | [53.13%, 54.00%] (n_pool=50075) |

## Paired delta vs `B_image_mean_cosine` (seed-level, image-prototype family only)

> Paired t-test uses per-seed accuracy (n_seeds samples), not per-query. For exact per-query McNemar (next section) we use the saved `_qry_labels`. **Methods that change prototype family (text → image) are excluded** from this table; their results are summarized separately in the per-class and overall-accuracy tables to avoid mixing prototype with metric.

| space | method | family | paired Δ (pp) | p-value (paired t) |
|---|---|---|---|---|
| projected_512_norm | `C_image_mean_euclidean_norm` | image_proto | +0.00 | 1 |
| projected_512_norm | `D_image_mean_euclidean_norm_as_raw` | image_proto | +0.00 | 1 |
| projected_512_norm | `class_diag_maha_eps0.0001` | image_proto | -2.06 | 0 |
| projected_512_norm | `class_diag_qda_eps0.0001` | image_proto | +5.11 | 0 |
| projected_512_norm | `shared_diag_maha_eps0.0001` | image_proto | +2.20 | 0 |
| projected_512_raw | `D_image_mean_euclidean_raw_512` | image_proto | +nan | nan |
| projected_512_raw | `class_diag_maha_eps0.0001` | image_proto | +nan | nan |
| projected_512_raw | `class_diag_qda_eps0.0001` | image_proto | +nan | nan |
| projected_512_raw | `shared_diag_maha_eps0.0001` | image_proto | +nan | nan |

## Prototype-family crossover (text vs image-prototype, NOT a metric ablation)

> The text-prototype baseline (`A_text_cosine`) and image-prototype methods use DIFFERENT prototype families. A gap between them is a **prototype gap**, not a **metric gap**. Do NOT use the values in this table to argue about Mahalanobis vs cosine; use the image-prototype-only table above.

| space | method (vs `B_image_mean_cosine`) | paired Δ (pp) | p-value (paired t) |
|---|---|---|---|
| projected_512_norm | `A_text_cosine` (family=text) | -38.05 | 0 |

## Per-query McNemar vs `B_image_mean_cosine` (pooled across seeds, image-family only)

> Exact two-sided binomial test on the *pooled* per-query correctness array across all seeds. n01 = baseline wrong, method right; n10 = baseline right, method wrong. Excludes prototype-family crossers.

| space | method | n01 | n10 | n_total | p-value |
|---|---|---|---|---|---|
| projected_512_norm | `C_image_mean_euclidean_norm` | 0 | 0 | 50075 | 1 |
| projected_512_norm | `D_image_mean_euclidean_norm_as_raw` | 0 | 0 | 50075 | 1 |
| projected_512_norm | `class_diag_maha_eps0.0001` | 2565 | 3595 | 50075 | 1.91e-39 |
| projected_512_norm | `class_diag_qda_eps0.0001` | 3865 | 1305 | 50075 | 6.35e-290 |
| projected_512_norm | `shared_diag_maha_eps0.0001` | 1795 | 695 | 50075 | 3.24e-111 |

## Per-class accuracy (mean over seeds)

- `A_text_cosine` (projected_512_norm): per-class = 64.78%|1.98%|51.56%|34.56%|1.27%|7.83%|1.41%
- `B_image_mean_cosine` (projected_512_norm): per-class = 44.83%|54.14%|33.85%|66.67%|35.40%|37.39%|80.99%
- `C_image_mean_euclidean_norm` (projected_512_norm): per-class = 44.83%|54.14%|33.85%|66.67%|35.40%|37.39%|80.99%
- `D_image_mean_euclidean_norm_as_raw` (projected_512_norm): per-class = 44.83%|54.14%|33.85%|66.67%|35.40%|37.39%|80.99%
- `class_diag_maha_eps0.0001` (projected_512_norm): per-class = 37.20%|48.31%|41.25%|30.89%|64.24%|53.04%|90.85%
- `class_diag_qda_eps0.0001` (projected_512_norm): per-class = 49.78%|62.55%|31.32%|79.51%|22.20%|44.35%|81.69%
- `shared_diag_maha_eps0.0001` (projected_512_norm): per-class = 47.53%|56.51%|38.33%|68.81%|35.03%|40.87%|81.69%
- `D_image_mean_euclidean_raw_512` (projected_512_raw): per-class = 45.37%|54.50%|34.24%|68.20%|35.40%|39.13%|80.28%
- `class_diag_maha_eps0.0001` (projected_512_raw): per-class = 31.36%|50.10%|34.05%|20.49%|75.43%|52.17%|87.32%
- `class_diag_qda_eps0.0001` (projected_512_raw): per-class = 49.78%|60.43%|40.47%|72.48%|37.03%|46.96%|86.62%
- `shared_diag_maha_eps0.0001` (projected_512_raw): per-class = 47.44%|57.39%|40.66%|69.11%|35.12%|43.48%|82.39%

## Shrinkage curves (mean ± std over seeds)

Naming: `toward_unit_variance` (λ=0 = scaled-Euclidean, λ=1 = class-Maha); `toward_class_specific` (λ=0 = shared-Maha, λ=1 = class-Maha).

### projected_512_norm / toward_class_specific

| λ | mean ± std | per-seed |
|---|---|---|
| 0.00 | 52.80% ± 0.00% | 52.8%,52.8%,52.8%,52.8%,52.8% |
| 0.01 | 52.78% ± 0.00% | 52.8%,52.8%,52.8%,52.8%,52.8% |
| 0.05 | 52.59% ± 0.00% | 52.6%,52.6%,52.6%,52.6%,52.6% |
| 0.10 | 52.26% ± 0.00% | 52.3%,52.3%,52.3%,52.3%,52.3% |
| 0.25 | 51.65% ± 0.00% | 51.7%,51.7%,51.7%,51.7%,51.7% |
| 0.50 | 50.48% ± 0.00% | 50.5%,50.5%,50.5%,50.5%,50.5% |
| 0.75 | 49.38% ± 0.00% | 49.4%,49.4%,49.4%,49.4%,49.4% |
| 1.00 | 48.55% ± 0.00% | 48.5%,48.5%,48.5%,48.5%,48.5% |

### projected_512_norm / toward_unit_variance

| λ | mean ± std | per-seed |
|---|---|---|
| 0.00 | 50.60% ± 0.00% | 50.6%,50.6%,50.6%,50.6%,50.6% |
| 0.01 | 50.75% ± 0.00% | 50.8%,50.8%,50.8%,50.8%,50.8% |
| 0.05 | 51.19% ± 0.00% | 51.2%,51.2%,51.2%,51.2%,51.2% |
| 0.10 | 51.68% ± 0.00% | 51.7%,51.7%,51.7%,51.7%,51.7% |
| 0.25 | 52.77% ± 0.00% | 52.8%,52.8%,52.8%,52.8%,52.8% |
| 0.50 | 54.32% ± 0.00% | 54.3%,54.3%,54.3%,54.3%,54.3% |
| 0.75 | 55.76% ± 0.00% | 55.8%,55.8%,55.8%,55.8%,55.8% |
| 1.00 | 57.20% ± 0.00% | 57.2%,57.2%,57.2%,57.2%,57.2% |

### projected_512_raw / toward_class_specific

| λ | mean ± std | per-seed |
|---|---|---|
| 0.00 | 53.56% ± 0.00% | 53.6%,53.6%,53.6%,53.6%,53.6% |
| 0.01 | 53.54% ± 0.00% | 53.5%,53.5%,53.5%,53.5%,53.5% |
| 0.05 | 53.29% ± 0.00% | 53.3%,53.3%,53.3%,53.3%,53.3% |
| 0.10 | 52.94% ± 0.00% | 52.9%,52.9%,52.9%,52.9%,52.9% |
| 0.25 | 52.45% ± 0.00% | 52.5%,52.5%,52.5%,52.5%,52.5% |
| 0.50 | 51.31% ± 0.00% | 51.3%,51.3%,51.3%,51.3%,51.3% |
| 0.75 | 50.22% ± 0.00% | 50.2%,50.2%,50.2%,50.2%,50.2% |
| 1.00 | 49.56% ± 0.00% | 49.6%,49.6%,49.6%,49.6%,49.6% |

### projected_512_raw / toward_unit_variance

| λ | mean ± std | per-seed |
|---|---|---|
| 0.00 | 50.98% ± 0.00% | 51.0%,51.0%,51.0%,51.0%,51.0% |
| 0.01 | 51.09% ± 0.00% | 51.1%,51.1%,51.1%,51.1%,51.1% |
| 0.05 | 51.47% ± 0.00% | 51.5%,51.5%,51.5%,51.5%,51.5% |
| 0.10 | 51.98% ± 0.00% | 52.0%,52.0%,52.0%,52.0%,52.0% |
| 0.25 | 52.94% ± 0.00% | 52.9%,52.9%,52.9%,52.9%,52.9% |
| 0.50 | 54.58% ± 0.00% | 54.6%,54.6%,54.6%,54.6%,54.6% |
| 0.75 | 55.98% ± 0.00% | 56.0%,56.0%,56.0%,56.0%,56.0% |
| 1.00 | 57.22% ± 0.00% | 57.2%,57.2%,57.2%,57.2%,57.2% |

## Automatic conclusions

- In `projected_512_norm`, best method is `class_diag_qda_eps0.0001` at 55.72% (vs baseline `B_image_mean_cosine` = 50.60%, Δ = +5.11pp).
- `toward_unit_variance` in `projected_512_raw`: best λ=1.0 → 57.22%, Δ over λ=0 endpoint (50.98%) = +6.24pp. λ=1 endpoint = 57.22%.
- `toward_unit_variance` in `projected_512_norm`: best λ=1.0 → 57.20%, Δ over λ=0 endpoint (50.60%) = +6.60pp. λ=1 endpoint = 57.20%.
