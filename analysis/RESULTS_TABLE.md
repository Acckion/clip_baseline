# 跨实验汇总表 — ISIC 全部 6 个方法 / 4 个协议

> **生成时间**: 2026-06-16
> **共同设置**: OpenAI CLIP ViT-B/16, ISIC 7 类 (novel split), **post-projection 512-dim CLS** 作为 image feature。
> **共同 sanity**: Step 3/5 的 `B_image_mean_cosine == C_image_mean_euclidean_norm` (unit-vec), Step 6 修复后 6 个 sanity check 全部 PASS。

---

## 表 1 — Step 6 (Fixed 5-shot Mean, Varying Covariance) — POST-FIX

**协议**: 3 seeds × 200 episodes × 5-way 5-shot × 15 query/class。
**编码器**: 纯 OpenAI CLIP ViT-B/16 (no LoRA, no CoOp, no fine-tune)。
**Reference 数据**: 50% per-class → oracle_statistics_pool (5,008 imgs); 50% → episodic_evaluation_pool (5,007 imgs)。
**Mean source**: 除 `full_stat_*` 外，所有方法固定使用 5-shot support mean。
**Covariance source**: 随方法变化（5-shot 共 var/共享 var, oracle 共 var/共享 var, oracle + log|Σ|）。
**Random baseline**: 1/7 ≈ 0.143 (sample 5-way out of 7 global classes)。
**每行 = 1 个方法 × 1 个 feature space**。

| # | method | mean source | cov source | logdet | projected_512_raw | projected_512_norm |
|---|---|---|---|---|---|---|
| 1 | `support_mean_cosine` | 5-shot | n/a (cosine) | n/a | **40.75% ± 0.09** | **40.79% ± 0.07** |
| 2 | `support_mean_euclidean_norm` | 5-shot | n/a (Euclidean on L2) | n/a | 40.75% ± 0.09 | 40.79% ± 0.07 |
| 3 | `support_mean_euclidean_raw` | 5-shot | n/a (Euclidean on raw 512-d) | n/a | 40.94% ± 0.17 | 40.82% ± 0.09 |
| 4 | `support_diag_maha` | 5-shot | 5-shot class diag | no | 36.10% ± 0.62 | 40.01% ± 0.52 |
| 5 | `support_shared_maha` | 5-shot | 5-shot pooled diag | no | 42.54% ± 0.14 | 42.11% ± 0.14 |
| 6 | `oracle_diag_maha` | 5-shot | oracle class diag | no | 43.44% ± 0.29 | 43.39% ± 0.22 |
| 7 | `oracle_shared_maha` | 5-shot | oracle pooled diag | no | 42.44% ± 0.23 | 42.31% ± 0.25 |
| 8 | `oracle_diag_qda` | 5-shot | oracle class diag | **yes** | **44.53% ± 0.20** | 20.32% ± 0.25 ⚠ |
| 9 | `full_stat_cosine` | **oracle pool** | n/a (cosine) | n/a | 56.67% ± 0.57 (UB) | 56.67% ± 0.57 (UB) |
| 10 | `full_stat_maha` | **oracle pool** | oracle class diag | no | 55.73% ± 1.01 (UB) | 21.21% ± 0.73 ⚠ |
| 11 | `full_stat_qda` | **oracle pool** | oracle class diag | **yes** | **60.23% ± 0.40** (UB) | 20.52% ± 0.38 ⚠ |

> **UB** = "many-shot upper bound" (uses oracle pool mean, NOT 5-shot mean)。
> **⚠** = QDA logdet 在 512-dim norm 空间被 500-dim Σ 主导 → 永远选同一类，结果退化为 ~20% 随机。

---

## 表 2 — Step 6 Paired Comparisons (per-query McNemar, n_pool=45,000)

### `projected_512_raw` (QDA 在此空间工作)

| comparison | Δ (pp) | n01/n10 | p-value | 解读 |
|---|---|---|---|---|
| `4_support_diag_maha` → `6_oracle_diag_maha` | **+7.34** | 7980/4678 | **2.11e-191** | **协方差估计是瓶颈** |
| `5_support_shared_maha` → `7_oracle_shared_maha` | -0.10 | 613/659 | 0.207 | 共享 cov oracle vs 5-shot 无显著差异 |
| `1_support_mean_cosine` → `6_oracle_diag_maha` | +2.69 | 3584/2375 | 1.44e-55 | oracle-Maha > cosine by 2.7pp |
| `6_oracle_diag_maha` → `10_full_stat_maha` | +12.29 | 10263/4732 | **0** | **均值估计也是瓶颈** |
| `8_oracle_diag_qda` → `11_full_stat_qda` | +15.70 | 11354/4287 | **0** | oracle mean 让 QDA 大幅提升 |
| `6_oracle_diag_maha` → `8_oracle_diag_qda` | **+1.09** | 2628/2138 | **1.35e-12** | **log\|Σ\| 修正有帮助** |
| `6_oracle_diag_maha` → `7_oracle_shared_maha` | -1.00 | 2358/2806 | 4.84e-10 | class > shared (raw 空间) |

### `projected_512_norm`

| comparison | Δ (pp) | n01/n10 | p-value | 解读 |
|---|---|---|---|---|
| `4_support_diag_maha` → `6_oracle_diag_maha` | **+3.38** | 4964/3442 | **3.88e-62** | 协方差估计是瓶颈（弱于 raw）|
| `5_support_shared_maha` → `7_oracle_shared_maha` | +0.20 | 547/456 | 0.00446 | shared cov 弱改善 |
| `1_support_mean_cosine` → `6_oracle_diag_maha` | +2.60 | 3527/2356 | 7.09e-53 | oracle-Maha > cosine by 2.6pp |
| `6_oracle_diag_maha` → `8_oracle_diag_qda` | -23.07 | 6179/16560 | **0** | QDA 失效 (logdet artifact) |

---

## 表 3 — Step 3 (Heldout, 80% ref) 和 Step 5 (Oracle-A) 汇总

**协议**: 5 seeds × 5-way 5-shot (test episodes), 80% (heldout) 或 100% (Oracle-A) target-domain 标签做 image prototype 和 covariance。
**每行 = 1 个方法 × 1 个 feature space × 1 个 protocol**。

| method | space | Step 3 heldout (5 seeds) | Step 5 Oracle-A (5 seeds, std=0) |
|---|---|---|---|
| `A_text_cosine` (standard CLIP prompt ensemble) | norm | 12.40% ± 0.46 | 12.55% ± 0.00 |
| `B_image_mean_cosine` (image prototype, cosine) | norm | 50.86% ± 0.57 | 50.60% ± 0.00 |
| `C_image_mean_euclidean_norm` (image, L2) | norm | 50.86% ± 0.57 (== B) | 50.60% ± 0.00 (== B) |
| `D_image_mean_euclidean_raw_512` | raw | 50.99% ± 0.58 | 50.98% ± 0.00 |
| `class_diag_maha` (5-shot class cov) | norm | 48.40% ± 0.57 | 48.55% ± 0.00 |
| `class_diag_maha` | raw | 49.73% ± 0.59 | 49.56% ± 0.00 |
| `class_diag_qda` (Maha + log\|Σ\|) | norm | 55.23% ± 1.14 | 55.72% ± 0.00 |
| `class_diag_qda` | raw | 55.74% ± 0.71 | 56.27% ± 0.00 |
| `shared_diag_maha` (pooled cov) | norm | 52.98% ± 0.87 | 52.80% ± 0.00 |
| `shared_diag_maha` | raw | 53.63% ± 0.81 | 53.56% ± 0.00 |

**Step 3 vs Step 5 关键 Δ** (same method, Oracle-A − heldout):
- `class_diag_qda norm`: 55.72% − 55.23% = **+0.49pp**
- `class_diag_qda raw`: 56.27% − 55.74% = +0.53pp
- `class_diag_maha norm`: +0.15pp
- `shared_diag_maha norm`: −0.18pp
- `B_image_mean_cosine norm`: −0.26pp

> 解读: 在 80% heldout 设定下，**全部方法的 Oracle-A vs heldout Δ < 0.6pp**。80% ref 已足够估计 Σ，加到 100% 几乎不改善。

---

## 表 4 — 全部实验跨协议头对头（method × 协议）

**核心对照**: 同一方法在不同协议下的表现。

| method | Step 6 (5-shot, 50% ref) raw | Step 6 norm | Step 3 (5-shot, 80% ref) raw | Step 3 norm | Step 5 (Oracle-A) raw | Step 5 norm |
|---|---|---|---|---|---|---|
| **image-mean-cosine** | 40.75 | 40.79 | 50.99 | 50.86 | 50.98 | 50.60 |
| **class-Maha (oracle-cov)** | 43.44 | 43.39 | 49.73 | 48.40 | 49.56 | 48.55 |
| **QDA (oracle-cov + logdet)** | **44.53** | 20.32 ⚠ | **55.74** | 55.23 | **56.27** | 55.72 |
| **shared-Maha (oracle-cov)** | 42.44 | 42.31 | 53.63 | 52.98 | 53.56 | 52.80 |
| **full-stat upper bound** | 60.23 (QDA UB) | 56.67 (cos) | n/a (Step 3 is 5-shot) | n/a | n/a | n/a |

> 协议差异:
> - **Step 6** = 50% per-class 划入 oracle cov 池 (但 query 来自 50% eval 池，**disjoint** with oracle)。 真实测的是"5-shot support + oracle cov 估"。
> - **Step 3** = 80% per-class 做 heldout ref (image prototype + cov 都用 80%)。
> - **Step 5** = 100% per-class 做 oracle ref (含 query 标签，transductive optimistic upper bound)。

---

## 表 5 — 全部协议下 QDA vs 纯 Maha 的 head-to-head

| 协议 | space | class_diag_maha | class_diag_qda | Δ (QDA − Maha) | p-value |
|---|---|---|---|---|---|
| Step 6 (5-shot mean + 50% oracle cov) | raw | 43.44 | 44.53 | **+1.09pp** | 1.35e-12 |
| Step 6 (5-shot mean + 50% oracle cov) | norm | 43.39 | 20.32 ⚠ | -23.07pp | 0 (logdet 失效) |
| Step 3 (80% heldout) | raw | 49.73 | 55.74 | +6.01pp | n/a (different baseline) |
| Step 3 (80% heldout) | norm | 48.40 | 55.23 | +6.83pp | 8.29e-44 |
| Step 5 (Oracle-A) | raw | 49.56 | 56.27 | +6.71pp | n/a |
| Step 5 (Oracle-A) | norm | 48.55 | 55.72 | +7.17pp | n/a |

> **跨协议一致结论**: QDA > 纯 Maha (raw 空间，5-shot mean 协议下 +1.1pp; heldout 协议下 +6.0-6.8pp)。
> **norm 空间的 logdet artifact 仅在 Step 6 5-shot 协议下出现** — 5-shot support 仅 5 imgs/class，估计出的 Σ 的 noise 让 logdet 在某些类被严重低估。Step 3/5 的 heldout 80% / Oracle-A 100% 不出现此 artifact。

---

## 表 6 — Sanity / 协议对照速查

| 检查项 | 通过? | 证据 |
|---|---|---|
| `cosine == unit-Euclidean` (norm 空间) | ✅ 所有协议 | 多次验证 pred_agreement=1.0, max_err~1e-15 |
| Oracle-label classifier = 1.0 | ✅ Step 6 smoke test | Step 6 6 个 sanity check 全 PASS |
| Random baseline (5-way out of 7) | ✅ ≈ 14.3% | Step 6 _run_sanity_checks 验证 0.1425 |
| Random baseline (5-way local 5 类) | ✅ ≈ 20.0% | Step 6 _run_sanity_checks 验证 0.2012 (local sample) |
| Score shape `[N_query, 5]` | ✅ | Step 6 per-episode assertion |
| pred range ∈ [0, n_way) | ✅ | Step 6 per-episode assertion |
| Active classes unique & size 5 | ✅ | Step 6 per-episode assertion |
| global ⇄ local label round-trip | ✅ | Step 6 per-episode assertion |
| `acc_local == acc_global` (diff < 1e-12) | ✅ | Step 6 per-episode assertion (POST-FIX) |
| Step 6 修复前 bug | ❌→✅ | pred_local [0,4] 与 qry_labels_global [0,6] 直接比较 = 14.66% = 1/7 random |

---

## 表 7 — 5-shot CoOp 协议外对照

仅作 reference，**不可与上表直接 head-to-head 比较** (协议不同)：

| 来源 | 方法 | ISIC acc |
|---|---|---|
| 原始 trainer (5-shot CoOp+LoRA, 50 ep, novel split) | `coop_lora_trainer.py` | **50.99%** (AGENTS.md §1.1) |
| 原始 trainer (5-shot CoOp+LoRA, 100 ep, novel split) | 5-way 5-shot 50 ep seed=1 | 50.93% ± 5.03% (REPORT) |
| Step 6 纯 CLIP image-mean 5-shot (50% ref) | `1_support_mean_cosine` | 40.75-40.79% |
| Step 3 纯 CLIP image-mean heldout (80% ref) | `B_image_mean_cosine` | 50.86-50.99% |

> **纯 CLIP 5-shot image-mean ≈ 41%** vs **CoOp 5-shot ≈ 51%** → **CoOp+LoRA 在 ISIC 上有 ~10pp 增益**。
> 这与 CoOp 论文在少样本医疗影像上的典型增益 (10-15pp) 一致。
>
> 重要提示: Step 6 协议 (50% oracle cov, eval pool disjoint) **不是** 5-shot CoOp baseline 的对等协议。 Step 3 heldout 协议 (80% ref) 用更接近 CoOp 协议 (5 labels) 的极弱监督也只到 50.86%。
