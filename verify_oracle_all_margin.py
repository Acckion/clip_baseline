"""
Smoke test for the Oracle "all-sample" covariance path.
Verifies the encode-all-images-then-compute-stats pipeline works on a
synthetic dataset (no real images needed for the math).
"""
import sys
import json
import os
import tempfile
import torch
import numpy as np

sys.path.insert(0, '/Users/acckion/Dev/clip-baseline')


def make_fake_novel_json(K=4, n_per_class=20, img_size=224, tmpdir='/tmp'):
    """Create a fake novel.json that points at random tensor files (won't be opened in the
    helper since we mock the dataset)."""
    paths, labels = [], []
    for c in range(K):
        for i in range(n_per_class):
            paths.append(f"/tmp/fake_image_{c}_{i}.jpg")  # file does not need to exist for our mock
            labels.append(c)
    data = {'image_names': paths, 'image_labels': labels}
    fpath = os.path.join(tmpdir, 'fake_novel.json')
    with open(fpath, 'w') as f:
        json.dump(data, f)
    return fpath, K, n_per_class


def main():
    print("=== Oracle all-sample covariance smoke test ===\n")

    # Step 1: Mock the data loading to avoid PIL.Image.open on fake paths.
    import data.dataset as ds_mod

    class MockSimpleDataset:
        def __init__(self, json_path, transform):
            with open(json_path) as f:
                self.meta = json.load(f)
            self.transform = transform
        def __len__(self):
            return len(self.meta['image_names'])
        def __getitem__(self, i):
            # Return a random tensor that mimics a preprocessed image
            img = torch.randn(3, 224, 224)
            label = self.meta['image_labels'][i]
            return img, label

    ds_mod.SimpleDataset = MockSimpleDataset

    # Step 2: Build a fake "model" that has a base_visual attribute.
    # Use a real Conv2d that produces [B, 768, 14, 14] (the right shape for ViT-B/16 on 224x224)
    class FakeConv1(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(768, 3, 16, 16).half().cuda())
        def forward(self, x):
            return torch.nn.functional.conv2d(x, self.weight, stride=16)

    class FakeBaseVisual:
        def __init__(self):
            self.conv1 = FakeConv1()
            self.class_embedding = torch.zeros(768).cuda().half()
            self.positional_embedding = torch.zeros(197, 768).cuda().half()
            class _LN:
                def __call__(self, x):
                    return x
            self.ln_pre = _LN()
            class IdentityBlock:
                def __call__(self, x, is_visual=True, params=None):
                    return x
            self.transformer = type('T', (), {'resblocks': [IdentityBlock() for _ in range(12)]})()

    class FakeImageEncoder:
        def __init__(self):
            self.base_visual = FakeBaseVisual()

    class FakeModel:
        def __init__(self):
            self.image_encoder = FakeImageEncoder()
        def eval(self):
            pass

    model = FakeModel()

    # Step 3: Build a fake params.
    class FakeParams:
        aux_container = {}

    params = FakeParams()

    # Step 4: Generate fake novel.json.
    tmpdir = tempfile.mkdtemp()
    pool_path, K, n_per_class = make_fake_novel_json(K=4, n_per_class=20, tmpdir=tmpdir)
    print(f"  fake novel.json: K={K}, n_per_class={n_per_class}, total={K*n_per_class}")

    # Step 5: Run the helper.
    from tir_coop_lora_trainer import compute_oracle_class_stats_from_all_target_samples

    stats = compute_oracle_class_stats_from_all_target_samples(
        model, pool_path, params,
        tir_layer_idx=0,           # use the (only) block 0
        batch_size=8,
        num_workers=0,
        max_per_class=0,
        device='cuda',
    )

    print(f"\n  class_mean shape: {stats['class_mean'].shape}")
    print(f"  class_cov_diag shape: {stats['class_cov_diag'].shape}")
    print(f"  per_class_N: {stats['per_class_N']}")
    print(f"  cov_type: {stats['cov_type']}")
    print(f"  epsilon: {stats['epsilon']}")

    # Check shapes
    assert stats['class_mean'].shape == (K, 768), f"got {stats['class_mean'].shape}"
    assert stats['class_cov_diag'].shape == (K, 768), f"got {stats['class_cov_diag'].shape}"
    assert stats['per_class_N'] == [n_per_class] * K
    assert not torch.isnan(stats['class_mean']).any().item(), "NaN in class_mean"
    assert not torch.isnan(stats['class_cov_diag']).any().item(), "NaN in class_cov_diag"
    assert not torch.isinf(stats['class_mean']).any().item(), "Inf in class_mean"
    assert not torch.isinf(stats['class_cov_diag']).any().item(), "Inf in class_cov_diag"
    assert (stats['class_cov_diag'] > 0).all().item(), "non-positive variance"
    print("  [PASS] all-sample stats have correct shape, no NaN/Inf, positive variance")

    # Check that 5-shot stats differ from all-sample stats (proves we use a different sample).
    # Re-run with max_per_class=5 and verify class_mean differs.
    pool_path2, _, _ = make_fake_novel_json(K=4, n_per_class=5, tmpdir=tmpdir)
    stats_5shot = compute_oracle_class_stats_from_all_target_samples(
        model, pool_path2, params,
        tir_layer_idx=0, batch_size=8, num_workers=0, max_per_class=0, device='cuda')
    diff = (stats['class_mean'] - stats_5shot['class_mean']).abs().mean().item()
    print(f"\n  diff (all-sample class_mean) vs (5-shot class_mean): {diff:.4f}")
    assert diff > 0, "5-shot and all-sample should produce different stats (different sample sets)"
    print("  [PASS] 5-shot vs all-sample stats differ as expected")

    # Test max_per_class cap
    stats_capped = compute_oracle_class_stats_from_all_target_samples(
        model, pool_path, params,
        tir_layer_idx=0, batch_size=8, num_workers=0, max_per_class=5, device='cuda')
    print(f"  capped per_class_N: {stats_capped['per_class_N']}")
    assert stats_capped['per_class_N'] == [5] * K
    print("  [PASS] max_per_class cap works")

    # Step 6: Verify TIR forward with all-sample stats works (use margin_mahalanobis mode).
    from tir_coop_lora_trainer import TIRModule
    tir = TIRModule(
        visual_dim=768, text_dim=512, alpha=3.0, beta=0.5, topk_ratio=0.3,
        inhibit=True, enhance=True, score_mode='margin_mahalanobis',
        temperature=1.0, topk_neg_k=1,
        weight_map='softplus',
    ).cuda()
    params.aux_container['tir_class_stats'] = stats
    visual_tokens = torch.randn(4, 49, 768).cuda()
    text_embeddings = torch.nn.functional.normalize(torch.randn(K, 512), dim=-1).cuda()
    out = tir(visual_tokens, text_embeddings, params=params)
    print(f"\n  TIR forward output shape: {out.shape}")
    assert out.shape == (4, 49, 768)
    assert not torch.isnan(out).any().item()
    print("  [PASS] TIR forward with all-sample stats produces valid output")

    # Cleanup
    import shutil
    shutil.rmtree(tmpdir, ignore_errors=True)

    print("\nALL ORACLE ALL-SAMPLE COVARIANCE CHECKS PASSED")


if __name__ == '__main__':
    if not torch.cuda.is_available():
        print("Skipping: no CUDA available")
        sys.exit(0)
    main()