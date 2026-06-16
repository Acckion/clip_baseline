# Multi-seed summary — ISIC_heldout_5seeds

- **# seeds**: 5 (seeds = [1, 2, 3, 4, 5])
- **Baseline method for paired test**: `B_image_mean_cosine`
- **# classes K**: 7
- **Protocol note**: this is a heldout / oracle protocol — image-reference prototype classifier with 80% of target-domain labels as reference. NOT comparable to 5-shot CoOp.

## Overall accuracy (mean ± std over seeds)

| space | method | n_seeds | overall | macro | balanced | pooled bootstrap 95% CI |
|---|---|---|---|---|---|---|
| projected_512_norm | `A_text_cosine` | 5 | 12.40% ± 0.46% | 23.72% ± 0.69% | 23.72% ± 0.69% | [11.74%, 13.02%] (n_pool=10015) |
| projected_512_norm | `B_image_mean_cosine` | 5 | 50.86% ± 0.57% | 50.98% ± 1.03% | 50.98% ± 1.03% | [49.94%, 51.85%] (n_pool=10015) |
| projected_512_norm | `C_image_mean_euclidean_norm` | 5 | 50.86% ± 0.57% | 50.98% ± 1.03% | 50.98% ± 1.03% | [49.94%, 51.85%] (n_pool=10015) |
| projected_512_norm | `D_image_mean_euclidean_norm_as_raw` | 5 | 50.86% ± 0.57% | 50.98% ± 1.03% | 50.98% ± 1.03% | [49.94%, 51.85%] (n_pool=10015) |
| projected_512_norm | `class_diag_maha_eps0.0001` | 5 | 48.40% ± 0.57% | 50.44% ± 0.95% | 50.44% ± 0.95% | [47.50%, 49.32%] (n_pool=10015) |
| projected_512_norm | `class_diag_qda_eps0.0001` | 5 | 55.23% ± 1.14% | 51.57% ± 0.97% | 51.57% ± 0.97% | [54.27%, 56.16%] (n_pool=10015) |
| projected_512_norm | `shared_diag_maha_eps0.0001` | 5 | 52.98% ± 0.87% | 53.44% ± 1.16% | 53.44% ± 1.16% | [52.04%, 53.92%] (n_pool=10015) |
| projected_512_raw | `D_image_mean_euclidean_raw_512` | 5 | 50.99% ± 0.58% | 51.24% ± 1.07% | 51.24% ± 1.07% | [50.06%, 51.96%] (n_pool=10015) |
| projected_512_raw | `class_diag_maha_eps0.0001` | 5 | 49.73% ± 0.59% | 48.32% ± 0.56% | 48.32% ± 0.56% | [48.82%, 50.62%] (n_pool=10015) |
| projected_512_raw | `class_diag_qda_eps0.0001` | 5 | 55.74% ± 0.71% | 53.60% ± 0.48% | 53.60% ± 0.48% | [54.78%, 56.68%] (n_pool=10015) |
| projected_512_raw | `shared_diag_maha_eps0.0001` | 5 | 53.63% ± 0.81% | 53.72% ± 0.98% | 53.72% ± 0.98% | [52.66%, 54.58%] (n_pool=10015) |

## Paired delta vs `B_image_mean_cosine` (seed-level, image-prototype family only)

> Paired t-test uses per-seed accuracy (n_seeds samples), not per-query. For exact per-query McNemar (next section) we use the saved `_qry_labels`. **Methods that change prototype family (text → image) are excluded** from this table; their results are summarized separately in the per-class and overall-accuracy tables to avoid mixing prototype with metric.

| space | method | family | paired Δ (pp) | p-value (paired t) |
|---|---|---|---|---|
| projected_512_norm | `C_image_mean_euclidean_norm` | image_proto | +0.00 | 1 |
| projected_512_norm | `D_image_mean_euclidean_norm_as_raw` | image_proto | +0.00 | 1 |
| projected_512_norm | `class_diag_maha_eps0.0001` | image_proto | -2.47 | 0.000173 |
| projected_512_norm | `class_diag_qda_eps0.0001` | image_proto | +4.36 | 0.000188 |
| projected_512_norm | `shared_diag_maha_eps0.0001` | image_proto | +2.12 | 0.000946 |
| projected_512_raw | `D_image_mean_euclidean_raw_512` | image_proto | +nan | nan |
| projected_512_raw | `class_diag_maha_eps0.0001` | image_proto | +nan | nan |
| projected_512_raw | `class_diag_qda_eps0.0001` | image_proto | +nan | nan |
| projected_512_raw | `shared_diag_maha_eps0.0001` | image_proto | +nan | nan |

## Prototype-family crossover (text vs image-prototype, NOT a metric ablation)

> The text-prototype baseline (`A_text_cosine`) and image-prototype methods use DIFFERENT prototype families. A gap between them is a **prototype gap**, not a **metric gap**. Do NOT use the values in this table to argue about Mahalanobis vs cosine; use the image-prototype-only table above.

| space | method (vs `B_image_mean_cosine`) | paired Δ (pp) | p-value (paired t) |
|---|---|---|---|
| projected_512_norm | `A_text_cosine` (family=text) | -38.46 | 3.22e-09 |

## Per-query McNemar vs `B_image_mean_cosine` (pooled across seeds, image-family only)

> Exact two-sided binomial test on the *pooled* per-query correctness array across all seeds. n01 = baseline wrong, method right; n10 = baseline right, method wrong. Excludes prototype-family crossers.

| space | method | n01 | n10 | n_total | p-value |
|---|---|---|---|---|---|
| projected_512_norm | `C_image_mean_euclidean_norm` | 0 | 0 | 10015 | 1 |
| projected_512_norm | `D_image_mean_euclidean_norm_as_raw` | 0 | 0 | 10015 | 1 |
| projected_512_norm | `class_diag_maha_eps0.0001` | 509 | 756 | 10015 | 3.97e-12 |
| projected_512_norm | `class_diag_qda_eps0.0001` | 728 | 291 | 10015 | 8.29e-44 |
| projected_512_norm | `shared_diag_maha_eps0.0001` | 341 | 129 | 10015 | 3.86e-23 |

## Per-class accuracy (mean over seeds)

- `A_text_cosine` (projected_512_norm): per-class = 64.13%|1.63%|52.82%|37.54%|1.27%|8.70%|0.00%
- `B_image_mean_cosine` (projected_512_norm): per-class = 45.56%|54.20%|33.01%|69.85%|36.27%|36.52%|81.43%
- `C_image_mean_euclidean_norm` (projected_512_norm): per-class = 45.56%|54.20%|33.01%|69.85%|36.27%|36.52%|81.43%
- `D_image_mean_euclidean_norm_as_raw` (projected_512_norm): per-class = 45.56%|54.20%|33.01%|69.85%|36.27%|36.52%|81.43%
- `class_diag_maha_eps0.0001` (projected_512_norm): per-class = 36.14%|48.55%|36.50%|29.23%|66.00%|45.22%|91.43%
- `class_diag_qda_eps0.0001` (projected_512_norm): per-class = 50.13%|62.25%|27.96%|78.15%|21.91%|39.13%|81.43%
- `shared_diag_maha_eps0.0001` (projected_512_norm): per-class = 48.25%|56.36%|37.48%|70.46%|36.55%|40.00%|85.00%
- `D_image_mean_euclidean_raw_512` (projected_512_raw): per-class = 46.01%|54.41%|32.43%|69.85%|35.73%|37.39%|82.86%
- `class_diag_maha_eps0.0001` (projected_512_raw): per-class = 30.85%|50.77%|29.32%|16.00%|77.55%|45.22%|88.57%
- `class_diag_qda_eps0.0001` (projected_512_raw): per-class = 50.85%|60.42%|36.31%|64.92%|36.27%|40.00%|86.43%
- `shared_diag_maha_eps0.0001` (projected_512_raw): per-class = 47.98%|57.35%|38.45%|69.23%|36.45%|40.87%|85.71%

## Shrinkage curves (mean ± std over seeds)

Naming: `toward_unit_variance` (λ=0 = scaled-Euclidean, λ=1 = class-Maha); `toward_class_specific` (λ=0 = shared-Maha, λ=1 = class-Maha).

### projected_512_norm / toward_class_specific

| λ | mean ± std | per-seed |
|---|---|---|
| 0.00 | 52.98% ± 0.87% | 51.8%,53.6%,52.2%,53.3%,54.1% |
| 0.01 | 52.90% ± 0.84% | 51.7%,53.6%,52.2%,53.1%,54.0% |
| 0.05 | 52.65% ± 0.79% | 51.5%,53.2%,52.0%,53.0%,53.6% |
| 0.10 | 52.33% ± 0.73% | 51.3%,52.6%,51.6%,52.9%,53.2% |
| 0.25 | 51.39% ± 0.67% | 50.6%,51.6%,50.6%,52.1%,52.1% |
| 0.50 | 50.27% ± 0.72% | 49.0%,50.6%,49.9%,51.0%,50.8% |
| 0.75 | 49.28% ± 0.83% | 47.9%,49.2%,49.1%,50.5%,49.7% |
| 1.00 | 48.40% ± 0.57% | 47.5%,48.3%,48.4%,49.3%,48.4% |

### projected_512_norm / toward_unit_variance

| λ | mean ± std | per-seed |
|---|---|---|
| 0.00 | 50.94% ± 0.64% | 50.2%,50.6%,50.6%,51.5%,51.9% |
| 0.01 | 50.99% ± 0.58% | 50.2%,50.8%,50.7%,51.6%,51.7% |
| 0.05 | 51.27% ± 0.80% | 50.1%,51.0%,51.0%,51.9%,52.4% |
| 0.10 | 51.64% ± 0.90% | 50.4%,51.2%,51.2%,52.5%,52.9% |
| 0.25 | 52.67% ± 0.77% | 51.6%,52.5%,52.2%,53.2%,53.8% |
| 0.50 | 54.28% ± 0.92% | 52.9%,54.8%,53.8%,54.4%,55.6% |
| 0.75 | 55.71% ± 0.94% | 54.9%,55.9%,54.5%,56.1%,57.2% |
| 1.00 | 57.00% ± 0.78% | 56.6%,57.1%,56.1%,56.9%,58.4% |

### projected_512_raw / toward_class_specific

| λ | mean ± std | per-seed |
|---|---|---|
| 0.00 | 53.63% ± 0.81% | 52.6%,53.9%,53.0%,53.8%,54.9% |
| 0.01 | 53.61% ± 0.81% | 52.6%,53.8%,52.9%,53.9%,54.9% |
| 0.05 | 53.40% ± 0.69% | 52.4%,53.6%,52.9%,53.7%,54.4% |
| 0.10 | 53.02% ± 0.69% | 52.2%,53.2%,52.3%,53.4%,54.0% |
| 0.25 | 51.86% ± 0.62% | 51.2%,51.9%,51.2%,52.7%,52.4% |
| 0.50 | 51.17% ± 0.88% | 49.7%,51.7%,50.6%,52.0%,51.8% |
| 0.75 | 50.43% ± 0.67% | 49.8%,50.1%,49.9%,51.5%,50.9% |
| 1.00 | 49.73% ± 0.59% | 49.7%,48.8%,49.4%,50.2%,50.5% |

### projected_512_raw / toward_unit_variance

| λ | mean ± std | per-seed |
|---|---|---|
| 0.00 | 50.99% ± 0.58% | 50.3%,50.8%,50.6%,51.4%,51.9% |
| 0.01 | 51.09% ± 0.53% | 50.4%,50.7%,50.9%,51.5%,51.9% |
| 0.05 | 51.40% ± 0.86% | 50.3%,51.0%,51.0%,52.2%,52.6% |
| 0.10 | 51.86% ± 0.84% | 50.8%,51.5%,51.3%,52.9%,52.8% |
| 0.25 | 52.80% ± 0.99% | 51.8%,52.5%,51.8%,53.7%,54.2% |
| 0.50 | 54.43% ± 0.92% | 53.2%,54.9%,53.6%,54.7%,55.8% |
| 0.75 | 55.85% ± 0.94% | 54.8%,56.3%,54.8%,56.1%,57.2% |
| 1.00 | 57.12% ± 0.79% | 56.9%,57.2%,55.9%,57.3%,58.4% |

## Automatic conclusions

- In `projected_512_norm`, best method is `class_diag_qda_eps0.0001` at 55.23% (vs baseline `B_image_mean_cosine` = 50.86%, Δ = +4.36pp).
- `toward_unit_variance` in `projected_512_raw`: best λ=1.0 → 57.12%, Δ over λ=0 endpoint (50.99%) = +6.13pp. λ=1 endpoint = 57.12%.
- `toward_unit_variance` in `projected_512_norm`: best λ=1.0 → 57.00%, Δ over λ=0 endpoint (50.94%) = +6.06pp. λ=1 endpoint = 57.00%.
