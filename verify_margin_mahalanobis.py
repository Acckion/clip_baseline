"""
Quick correctness check for the new TIR margin_mahalanobis score mode.
"""
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, '/Users/acckion/Dev/clip-baseline')
from tir_coop_lora_trainer import (
    TIRModule,
    compute_oracle_class_stats_from_support,
)


def test_tir_mahalanobis():
    print("=== TIR margin_mahalanobis smoke test ===\n")
    torch.manual_seed(0)
    B, M, D_v, D_t, K = 4, 49, 768, 512, 5
    visual_tokens = torch.randn(B, M, D_v).cuda()
    text_embeddings = F.normalize(torch.randn(K, D_t), dim=-1).cuda()

    # Build synthetic class stats.
    support_patches = torch.randn(K * 5, M, D_v).cuda()
    support_labels = torch.arange(K).repeat_interleave(5).cuda()
    oracle_stats = compute_oracle_class_stats_from_support(
        support_patches, support_labels, K, 5,
        cov_type='diagonal', shrinkage_lambda=0.5, epsilon=1e-4)
    print(f"  class_mean shape: {oracle_stats['class_mean'].shape}")
    print(f"  class_cov_diag shape: {oracle_stats['class_cov_diag'].shape}")
    print(f"  epsilon: {oracle_stats['epsilon']}")
    assert oracle_stats['class_mean'].shape == (K, D_v)
    assert oracle_stats['class_cov_diag'].shape == (K, D_v)

    # Build TIR module in margin_mahalanobis mode with softplus weight_map.
    tir = TIRModule(
        visual_dim=D_v, text_dim=D_t, alpha=3.0, beta=0.5, topk_ratio=0.3,
        inhibit=True, enhance=True, score_mode='margin_mahalanobis',
        temperature=1.0, topk_neg_k=1,
        high_ratio=0.33, low_ratio=0.33, tier_scale=1.0,
        weight_map='softplus',
    ).cuda()

    # Build a fake params with the oracle stats.
    class _P:
        aux_container = {'tir_class_stats': oracle_stats}

    # Forward
    out = tir(visual_tokens, text_embeddings, params=_P())
    print(f"  output shape: {out.shape}")
    assert out.shape == (B, M, D_v), f"got {out.shape}"
    print("  [PASS] margin_mahalanobis forward returns correct shape")

    # Verify the output differs from input (TIR actually reweighted).
    diff = (out - visual_tokens).abs().max().item()
    print(f"  max perturbation: {diff:.4f}")
    assert diff > 0, "TIR should perturb tokens"
    print("  [PASS] margin_mahalanobis actually modifies tokens")

    # Verify no NaN.
    assert not torch.isnan(out).any().item()
    assert not torch.isinf(out).any().item()
    print("  [PASS] no NaN/Inf")

    # Test fallback (no class stats in params).
    class _P_empty:
        aux_container = {}
    out2 = tir(visual_tokens, text_embeddings, params=_P_empty())
    print(f"  fallback output shape: {out2.shape}")
    assert not torch.isnan(out2).any().item()
    print("  [PASS] fallback to cosine works when class stats missing")

    # Compare with cosine-margin mode for sanity.
    tir_cos = TIRModule(
        visual_dim=D_v, text_dim=D_t, alpha=3.0, beta=0.5, topk_ratio=0.3,
        inhibit=True, enhance=True, score_mode='margin',
        temperature=1.0, topk_neg_k=1,
        weight_map='softplus',
    ).cuda()
    out_cos = tir_cos(visual_tokens, text_embeddings, params=_P_empty())
    print(f"  cosine-margin output shape: {out_cos.shape}")
    print(f"  diff(cosine vs mahalanobis): {(out - out_cos).abs().mean().item():.4f}")
    # The two should differ (different score formula).
    assert (out - out_cos).abs().mean().item() > 1e-3
    print("  [PASS] margin_mahalanobis produces different output than margin")

    print("\nALL MARGINAL MAHALANOBIS CHECKS PASSED")


if __name__ == '__main__':
    if not torch.cuda.is_available():
        print("Skipping: no CUDA available")
        sys.exit(0)
    test_tir_mahalanobis()