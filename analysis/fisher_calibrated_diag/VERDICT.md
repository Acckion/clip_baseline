# Fisher Calibrated Margin — Final Verdict

**Status: NO-GO (1/4 pass)**
**Date: 2026-06-16 (D2 bugfix applied at 22:00)**
**Dataset: ISIC, 5-way 5-shot, 20 episodes, seed=1, finetune_epoch=100, tir_layer=10**

## Summary

| Diagnostic | Metric | Value | Threshold | Verdict |
|---|---|---|---|---|
| D1 | Pearson(S3 × g) − Pearson(S1) | **−0.149** | ≥ +0.02 | ❌ FAIL |
| D2 | AUC(M_ab, hard pair) | **0.394** | > 0.55 | ❌ FAIL |
| D3 | \|Δacc(S1) − Δacc(S3)\| | **0.000** | ≤ 0.005 | ✅ PASS |
| D5 | M(easy) / M(hard) | **0.889** | > 1.30 | ❌ FAIL |

**Phase 1 (offline diagnostic) outcome: NO-GO. Phase 2 (trainer integration) is also NO-GO.**

## Key findings

1. **D1 −0.149** — Fisher-calibrated margin (S3, m_cos · g(M_ab)) is **strictly worse**
   at predicting the proxy counterfactual contribution than the plain cosine
   margin (S1). The g(M_ab) multiplicative factor introduces noise that
   hurts the rank correlation.

2. **D2 0.394 (after bugfix)** — **反相关**：M_ab 大的类对反而**更**容易被分类器搞混。
   原版 0.500 是代码 bug（`y_true = -errs` 让 pos 永远为空），修好后真实信号是 0.394。
   这比"完全无关"更糟——方向**反**了。

3. **D5 0.889** — 与 D2 一致：易类对（err=0）的 M 比难类对（err>0）的 M **小**，
   Fisher directional 指标与"类对难度"反向。

4. **D3 0.000** — 唯一 PASS。校准没有改变预测翻转率，本质是 g(M)≈1 恒等映射。

## D2 Bug 历史

- **2026-06-16 21:30 初次报告**：D2 AUC=0.500（20/20 episode），判为 NO-GO。
- **2026-06-16 22:00 用户质疑**："有没有可能你算错了？"
- **Bug 发现**：`diag_d2_hard_pair_auc` 中 `y_true = -errs`，由于 `errs ≥ 0` 永远成立，`y_true ≤ 0` 永远成立，
  导致 `pos = y_true > 0` 永远为空 → 命中 `n_pos==0` 分支 → 永远返回 0.5。
- **修复**：用 `y_true = (errs == 0).astype(int)`（1=易类对，0=难类对），
  保持 `y_score = M_ab`，AUC 语义为"易类对的 M 是否系统大于难类对"。
- **修复后 D2 = 0.394**：M_ab **反相关**于类对难度 → 真实 NO-GO 证据更强。

## 与 prior NO-GO 的一致性

与 `analysis/oracle_margin_conclusion.md` (2026-06-16) 一致 — 协方差信息在 CLIP
投影空间对 patch 判别力无帮助。Fisher directional margin (per-class-pair 标量) 与
per-patch Mahalanobis 数学含义不同，但经验模式相同：**patch 重要性由局部判别关系
决定，与类间分布几何无关甚至反向**。

## 反向相关的可能机制

- D2/D5 都显示 M_ab 越大 → 类对**越难**分
- 一个猜测：高 M 类对的几何上"清晰"反而让分类器对**边缘 patch** 过度自信，
  在 5-shot 设定下被单点噪声带偏
- 这与 `oracle_margin_conclusion.md` 报告的"cosine 强 3.7 倍"一致 — cosine
  衡量的是方向一致性，Fisher 加了"沿连接方向的方差"反而引入误导信号

## Phase 2 状态

**已执行（用户坚持）**：基于 4 个 D1-D5 PASS 不满足但仍 trainer 接入测试。

**Phase 2 训练结果**（ISIC 100 ep × 50 iter）：
- S3 (margin_fisher_calib): 48.48% ± 2.20% (−2.51pp vs baseline 50.99%)
- S4 (margin_fisher_add): 48.53% ± 2.17% (−2.46pp vs baseline)
- 两个变体**都负向**，与离线 D1 结论一致

**最终判定**：NO-GO，不扩展到 EuroSAT / Crop / ChestX。

## Output files

- `analysis/fisher_calibrated_diag/ISIC_seed1_ep20_epoch100.json` — per-episode raw + verdict
- `analysis/fisher_calibrated_diag/ISIC_seed1_ep20_epoch100.md` — formatted report (D1–D5 tables)
- `analysis/diagnose_fisher_calibrated_margin.py` — diagnostic script (reusable)
- `tir_fisher_coop_lora_trainer.py` — Phase 2 trainer (隔离, 不污染 baseline)
- `verify_fisher_calibrated.py` — smoke test (6/6 pass)
- `output/log/ISIC/tir_fisher_coop_lora/*.txt` — Phase 2 training logs

## Reproducibility

```bash
cd /media/data2/fbh/clip-baseline
CUDA_VISIBLE_DEVICES=0 /media/data1/miniconda3/envs/lkr2/bin/python -u \
    analysis/diagnose_fisher_calibrated_margin.py \
    --dataset ISIC --data_path /media/data2/fbh/cdfsl_dataset/ \
    --n_episodes 20 --finetune_epoch 100 \
    --oracle_max_per_class 200 \
    --tir_layer 10 \
    --M0 1.5 --tau_M 0.5 --alpha_fuse 0.3 \
    --output_dir analysis/fisher_calibrated_diag/ \
    --out_tag ISIC_seed1_ep20_epoch100
```

Wall time: ~9 minutes (20 episodes × 26 s/episode) on a single RTX 3090.
