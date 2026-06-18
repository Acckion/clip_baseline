# Fisher Calibrated Margin — NO-GO 2026-06-16

## Verdict
**NO-GO.** Per-class-pair Fisher directional margin M_ab = ‖μ_a − μ_b‖ / √(uᵀ (Σ_a + Σ_b) u) underperforms baseline on ISIC.

## Diagnostic
- Phase 1 (20 ep oracle cov): D2 Spearman = +0.394 (counter-intuitive: larger margin → harder to classify)
- Phase 2 (100 ep × 50 iter, training): S3 = 48.48%, S4 = 48.53% — both below baseline 50.99%
- See: `analysis/oracle_margin_conclusion.md`, `analysis/fisher_calibrated_diag/ISIC_seed1_ep20_epoch100.md`

## Archived Files
- `tir_fisher_coop_lora_trainer.py` (was: `/tir_fisher_coop_lora_trainer.py`)
- Future re-attempts: keep this archive for reproducibility. New variants should be branched off main or `tir-margin-cov-softplus`.
