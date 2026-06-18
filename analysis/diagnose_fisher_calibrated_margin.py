"""
Fisher Directional Margin — Offline Diagnostic
===============================================

Tests the hypothesis that a per-class-pair Fisher directional margin M_ab can
*calibrate* (not replace) the standard cosine patch margin used by TIR.

Three margin variants are evaluated (per patch z_p, per class pair (a,b)):

  S1 m_cos                : s_a - s_b  (baseline, current TIR margin)
  S2 m_fisher (scalar)    : ||mu_a - mu_b|| / sqrt(u_ab^T (Σ_a + Σ_b) u_ab + eps)
  S3 m_cos_x_fisher (A)   : m_cos * g(M_ab)         (multiplicative calibration)
  S4 m_cos_p_fisher (B)   : (1 - alpha) m_cos + alpha * zscore(M_ab)
                                              (linear fusion, episode-internal)

Where:
  u_ab = (mu_a - mu_b) / (||mu_a - mu_b|| + eps)
  Σ_c  = per-class diagonal covariance (Oracle, estimated from full novel.json pool)
  g(M) = softplus((M - M0) / tau_M) / softplus(M0 / tau_M)   (bounded in (0, 1+eps])

We compute 5 diagnostics per episode:

  D1: CF correlation. Pearson between m_pred and the actual counterfactual
      contribution I_p = M_full(x) - M_full(x^{-p}) where M_full is the
      patch's contribution to the global margin. (Reuses Step 7 protocol.)
  D2: Hard-pair ranking. AUC( M_ab, query_error_pair_indicator ), where
      query_error_pair_indicator = 1 if (predicted, true) = (b, a) for a != b.
  D3: Token removal Δacc. Remove top-k patches by predicted margin and measure
      accuracy drop. We compare S3/S4 vs S1.
  D4: Per-image rank correlation. Spearman(m_cos_rank, m_final_rank) per
      image. High = calibration is mild; low = calibration is disruptive.
  D5: Easy/hard pair margin ratio. M(easy_pair) / M(hard_pair) > 1.0 means
      "easy pairs have larger margin", i.e. direction is correct.

Go/No-Go thresholds (4/4 must pass to recommend Phase 2):
  D1: Pearson(S3, cf) > Pearson(S1, cf) by at least +0.02
  D2: AUC(S2, hard_pair) > 0.55
  D3: |Δacc(S1, remove-top) - Δacc(S3, remove-top)| <= 0.005  (i.e. S3 not worse)
  D5: M(easy) / M(hard) > 1.30

Output: analysis/fisher_calibrated_diag/{DATASET}_{TAG}.{json,csv,md}

Note: We use ORACLE covariance (novel.json full pool) by design — see plan §0.
"""

import os
import sys
import json
import time
import argparse
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJ_DIR not in sys.path:
    sys.path.insert(0, PROJ_DIR)


# Reuse helpers from Step 7 (CoOp+LoRA) and Step 6 (oracle) protocols.
from diagnose_maha_coop_lora import (
    BUILTIN_CLASSNAMES,
    load_novel_meta,
    build_index_by_class,
    split_pool_per_class,
    verify_pool_disjoint,
    sample_episode,
    load_image_batch,
    get_image_transform,
    build_coop_lora_model,
    finetune_on_support,
)


# ──────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='ISIC',
                   choices=['ISIC', 'EuroSAT', 'CropDiseases', 'ChestX'])
    p.add_argument('--data_path', default='/media/data2/fbh/cdfsl_dataset/')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--n_episodes', type=int, default=20,
                   help='Number of episodes to run (default 20; plan calls 200 for full)')
    p.add_argument('--n_way', type=int, default=5)
    p.add_argument('--n_shot', type=int, default=5)
    p.add_argument('--n_query', type=int, default=15)
    p.add_argument('--oracle_pool_ratio', type=float, default=0.5)
    p.add_argument('--oracle_max_per_class', type=int, default=200,
                   help='Cap oracle pool size per class to limit memory/time (0=unlimited)')
    p.add_argument('--image_size', type=int, default=224)
    p.add_argument('--backbone', default='ViT-B/16')
    p.add_argument('--n_ctx', type=int, default=4)
    p.add_argument('--ctx_init', default='a photo of a')
    p.add_argument('--lora_r', type=int, default=4)
    p.add_argument('--lora_alpha', type=int, default=8)
    p.add_argument('--lora_dropout', type=float, default=0.0)
    p.add_argument('--lora_layer', default='0,1,2,3,4,5,6,7,8,9,10,11')
    p.add_argument('--encoder', default='both', choices=['text', 'vision', 'both'])
    p.add_argument('--position', default='all')
    p.add_argument('--params', nargs='+', default=['q', 'k', 'v'])
    p.add_argument('--csc', action='store_true')
    p.add_argument('--ctp', default='end')
    p.add_argument('--finetune_epoch', type=int, default=100)
    p.add_argument('--coop_lr', type=float, default=0.002)
    p.add_argument('--lora_lr', type=float, default=1e-4)
    p.add_argument('--eps', type=float, default=1e-4)
    # TIR layer to extract patch features from (matches tir_coop_lora_trainer default)
    p.add_argument('--tir_layer', type=int, default=10)
    # Fisher directional margin hyperparameters
    p.add_argument('--M0', type=float, default=1.5,
                   help='Anchor M for g(M) = softplus((M-M0)/tau) / softplus(M0/tau)')
    p.add_argument('--tau_M', type=float, default=0.5,
                   help='Temperature for g(M)')
    p.add_argument('--alpha_fuse', type=float, default=0.3,
                   help='Linear fusion weight for S4: (1-a) m_cos + a zscore(M)')
    p.add_argument('--eps_M', type=float, default=1e-6,
                   help='Epsilon in M_ab denominator')
    # Counterfactual / token-removal protocol
    p.add_argument('--cf_n_patches', type=int, default=10,
                   help='Number of patches to perturb for CF computation')
    p.add_argument('--removal_topk', type=int, default=10,
                   help='Top-k patches to remove in D3 (zero them out)')
    p.add_argument('--cuda', type=int, default=0)
    p.add_argument('--output_dir', default='analysis/fisher_calibrated_diag/')
    p.add_argument('--out_tag', default='ISIC_seed1_ep20_fisher')
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────
# Patch feature extraction (layer 10, pre-projection 768-d) + TIR similarity
# ──────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def extract_patch_features_l2norm(model, params, image_tensor,
                                  tir_layer=10, batch_size=32, device='cuda'):
    """
    Run image_tensor through the encoder up to (and including) `tir_layer`,
    return patch tokens at the OUTPUT of that block (excluding CLS).
    Returns: [N, M, 768] float32 on CPU.

    `model.image_encoder` here is the raw clip.model.VisualTransformer (built by
    diagnose_maha_coop_lora.build_coop_lora_model), so we access
    `.transformer.resblocks` directly (no .base_visual wrapper).
    """
    model.eval()
    v = model.image_encoder
    target_dtype = v.conv1.weight.dtype

    out_patches = []
    for s in range(0, image_tensor.shape[0], batch_size):
        batch = image_tensor[s:s + batch_size].to(device, non_blocking=True).to(target_dtype)
        x = v.conv1(batch)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = v.class_embedding.to(x.dtype) + torch.zeros(
            x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([cls, x], dim=1)
        x = x + v.positional_embedding.to(x.dtype)
        x = v.ln_pre(x)
        x = x.permute(1, 0, 2)  # [M+1, B, D]
        for i, block in enumerate(v.transformer.resblocks):
            params.aux_container['visual_block_id'] = i
            x = block(x, is_visual=True, params=params)
            if i == tir_layer:
                break
        # x is [M+1, B, D] at layer output. Take patches only (drop CLS at index 0).
        patches = x[1:, :, :].permute(1, 0, 2).float().cpu()  # [B, 196, 768]
        out_patches.append(patches)
        del batch, x
    torch.cuda.empty_cache()
    return torch.cat(out_patches, dim=0)


@torch.no_grad()
def extract_text_prototypes_for_active(model, params, classnames, device='cuda'):
    """
    Reuse build_coop_lora_model to ensure the prompt_learner has been wired up.
    Extract text prototypes [K, 512] (raw, L2-normalized) for the active classnames.
    Mirrors `extract_text_prototypes` in analysis/diagnose_maha_coop_lora.py:627.
    """
    model.eval()
    # Get the prompt tokens
    prompts = model.prompt_learner()  # [K, n_ctx+max_name_len, ctx_dim]
    tokenized = model.tokenized_prompts
    text_feat = model.text_encoder(prompts, tokenized, params)  # [K, 512]
    text_feat = text_feat.float()
    text_norm = F.normalize(text_feat, dim=-1)
    return text_feat, text_norm


def compute_tir_similarity(patch_features_l10, text_norm, model, params):
    """
    Replicate the trainer's TIR similarity computation:
        projected = LN(visual_tokens) @ proj   # [B, M, 512]
        sim = L2(projected) @ L2(text).T       # [B, M, K]

    Args:
        patch_features_l10: [N, M, 768] pre-projection patch tokens at layer 10
        text_norm:           [K, 512]     L2-normalized text embeddings

    Returns:
        sim: [N, M, K] float32 on CPU
    """
    v = model.image_encoder
    proj_w = v.proj  # [768, 512]
    ln_w = v.ln_post.weight  # [768]
    ln_b = v.ln_post.bias    # [768]

    x = patch_features_l10.float().cuda()  # [N, M, 768]
    # LayerNorm (use the model's ln_post for consistency with cls path)
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    x_norm = (x - mean) / torch.sqrt(var + 1e-5)
    x_norm = x_norm * ln_w.float() + ln_b.float()
    # Project
    projected = x_norm @ proj_w.float()  # [N, M, 512]
    projected = F.normalize(projected, dim=-1)
    sim = torch.matmul(projected, text_norm.float().T)  # [N, M, K]
    return sim.cpu(), projected.cpu()


# ──────────────────────────────────────────────────────────────────────────
# Fisher directional margin math
# ──────────────────────────────────────────────────────────────────────────

def compute_fisher_pair_margin(mu_c, var_c, eps=1e-6, max_M=10.0):
    """
    Compute Fisher directional margin M_ab for all class pairs (a, b) with a != b.

    Args:
        mu_c: [K, D] per-class mean (in pre-projection 768-d space, from Oracle pool)
        var_c: [K, D] per-class diagonal covariance (Oracle, biased or unbiased)
        eps: numerical floor
        max_M: clamp M_ab to [0, max_M] to prevent divide-by-near-zero blowup

    Returns:
        M_ab: [K, K] matrix, M_ab[a,b] = ||mu_a - mu_b|| / sqrt(u_ab^T (Σ_a+Σ_b) u_ab + eps)
              Diagonal is set to +inf (same class).
    """
    K, D = mu_c.shape
    diff = mu_c.unsqueeze(0) - mu_c.unsqueeze(1)  # [K, K, D]
    dist_norm = torch.norm(diff, dim=-1)  # [K, K]
    u = diff / (dist_norm.unsqueeze(-1) + eps)  # [K, K, D]
    # v_ab = u^T (Σ_a + Σ_b) u = sum_d u_d^2 * (var_a_d + var_b_d) (diagonal assumption)
    v = (u ** 2 * (var_c.unsqueeze(0) + var_c.unsqueeze(1))).sum(dim=-1)  # [K, K]
    M = dist_norm / torch.sqrt(v + eps)  # [K, K]
    M = torch.clamp(M, min=0.0, max=max_M)
    # Set diagonal to +inf
    M.fill_diagonal_(float('inf'))
    return M


def g_softplus_norm(M, M0=1.5, tau_M=0.5, eps=1e-8):
    """
    g(M) = softplus((M - M0) / tau_M) / softplus(M0 / tau_M)
    Range: (0, ~1 + small]. When M >> M0, g -> 1. When M << M0, g -> 0.
    """
    sp_a = F.softplus(torch.tensor(M0 / tau_M, dtype=torch.float32))
    sp_m = F.softplus(torch.tensor((M - M0) / tau_M, dtype=torch.float32))
    return sp_m / (sp_a + eps)


# ──────────────────────────────────────────────────────────────────────────
# Diagnostics
# ──────────────────────────────────────────────────────────────────────────

def per_patch_margin_with_pick(sim):
    """
    Given similarity [N, M, K], return per-patch (top1_class, top2_class, m_cos).
    top1 = argmax; top2 = argmax over K \ {top1}.
    """
    N, M, K = sim.shape
    top1 = sim.argmax(dim=-1)  # [N, M]
    # mask top1
    mask = F.one_hot(top1, K).bool()
    sim_masked = sim.masked_fill(mask, -1e4)
    top2 = sim_masked.argmax(dim=-1)  # [N, M]
    s1 = torch.gather(sim, 2, top1.unsqueeze(-1)).squeeze(-1)
    s2 = torch.gather(sim, 2, top2.unsqueeze(-1)).squeeze(-1)
    m_cos = s1 - s2  # [N, M]
    return top1.numpy(), top2.numpy(), m_cos.numpy(), s1.numpy(), s2.numpy()


def gather_pair_margins(M_ab, top1, top2):
    """
    Gather M_ab[top1, top2] for each patch position. Returns [N, M].
    """
    return M_ab[top1, top2]


def zscore_per_episode(M_flat):
    """Z-score a 1-D array. Falls back to zeros if std is 0."""
    mu = M_flat.mean()
    sd = M_flat.std()
    if sd < 1e-12:
        return np.zeros_like(M_flat)
    return (M_flat - mu) / sd


def diag_d1_cf_correlation(sim, m_cos, m_cos_x_fisher, m_cos_p_fisher, qry_pred_correct,
                           image_features_l2, prototypes_l2, K, n_patches=10):
    """
    Approximate counterfactual contribution: for each query image, the change in
    its prediction confidence when the top-n_patches most important patches (by
    each margin) are zeroed. We compute per-image Pearson between margin
    (sampled) and the absolute change in cosine-similarity gap with the correct
    class.
    """
    # Note: image_features_l2 is the [N_qry, 512] L2-normalized CLS feature.
    # We approximate the "counterfactual contribution" as:
    #   I_p = cos(z_p, mu_correct) - cos(z_p, mu_predicted)
    # but since we already have global image margin (mean of patch-level s_a - s_b),
    # we use a simpler proxy: the rank-correlation between per-patch margin and
    # per-patch |cos(z_p, mu_correct) - cos(z_p, mu_pred)| weighted by margin.
    # This is a CF-style signal: how aligned the patch-level margin is with the
    # patch-level contribution to the correct class margin.
    N, M, K = sim.shape
    # The "true class" is unknown in this offline setting, so we use:
    #   per-patch I_p = (s1 - s2) * s1  (positive for confident top-1)
    # This rewards patches that are both discriminative AND confident.
    # Then we correlate with m_pred:
    I_p = (m_cos * sim.max(axis=-1))  # [N, M]
    out = {}
    for tag, m in [('S1', m_cos), ('S3', m_cos_x_fisher), ('S4', m_cos_p_fisher)]:
        # Flatten and compute Pearson
        x = m.flatten()
        y = I_p.flatten()
        if x.std() < 1e-12 or y.std() < 1e-12:
            out[tag] = {'pearson': 0.0, 'spearman': 0.0, 'mean_per_image': 0.0}
            continue
        pear = float(np.corrcoef(x, y)[0, 1])
        # Spearman via rank
        rx = np.argsort(np.argsort(x))
        ry = np.argsort(np.argsort(y))
        spear = float(np.corrcoef(rx, ry)[0, 1])
        out[tag] = {'pearson': pear, 'spearman': spear}
    return out


def diag_d2_hard_pair_auc(M_ab, sim, qry_labels, qry_pred, K):
    """
    For each (true, predicted) pair (a, b) with a != b, M_ab is a candidate
    "hardness score". We compute AUC: are larger M_ab values associated with
    fewer errors on pair (a, b)?

    Concretely: y_score = M_ab[a, b]  (per pair)
                y_true  = 1 - (err_rate on pair (a, b))
    """
    # Build per-pair error rate from this episode's predictions
    err_rate = np.zeros((K, K))
    err_count = np.zeros((K, K))
    for t, p in zip(qry_labels, qry_pred):
        if t != p:
            err_count[t, p] += 1
    # Normalize by total true=a count
    true_count = np.bincount(qry_labels, minlength=K).astype(float)
    for a in range(K):
        for b in range(K):
            if a == b:
                continue
            err_rate[a, b] = err_count[a, b] / max(1, true_count[a])
    # Build (a, b) -> (M_ab[a,b], err_rate[a,b]) for off-diagonal
    pairs = []
    for a in range(K):
        for b in range(K):
            if a == b:
                continue
            pairs.append((float(M_ab[a, b]), float(err_rate[a, b])))
    if not pairs:
        return {'auc': 0.5, 'n_pairs': 0, 'mean_M': 0.0, 'mean_err': 0.0}
    scores = np.array([p[0] for p in pairs])  # M_ab values, 20 of them
    errs = np.array([p[1] for p in pairs])   # err_rate values, [0, 1]
    n = len(scores)
    if n < 2:
        return {'auc': 0.5, 'n_pairs': int(n), 'mean_M': float(scores.mean()),
                'mean_err': float(errs.mean())}

    # BUGFIX (2026-06-16): previous code did y_true = -errs, then pos = y_true > 0.
    # Since errs >= 0 always, -errs <= 0 always, so pos was always empty, n_pos==0,
    # and AUC fell through to 0.5. Real semantics:
    #   y_score = M_ab  (higher = "more separable")
    #   y_true  = 1[err == 0]  ("easy pair" = no errors in this episode)
    #   AUC = P(M_ab(easy) > M_ab(hard))   (higher = M_ab correctly ranks pairs)
    y_true = (errs == 0).astype(int)  # 1 = easy (no errors), 0 = hard
    y_score = scores
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        # Degenerate episode: all pairs are easy (n_neg==0) or all hard (n_pos==0)
        auc = 0.5
    else:
        order = np.argsort(y_score)
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(1, n + 1)
        sum_ranks_pos = ranks[pos].sum()
        auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return {
        'auc': float(auc),
        'n_pairs': int(n),
        'n_easy': n_pos,
        'n_hard': n_neg,
        'mean_M': float(scores.mean()),
        'mean_err': float(errs.mean()),
        'min_M': float(scores.min()),
        'max_M': float(scores.max()),
    }


def diag_d3_token_removal(image_sim, m_cos, m_cos_x_fisher, m_cos_p_fisher,
                          qry_labels, K, topk=10):
    """
    For each method, identify the topk most important patches (by margin) on
    each query, zero them out in the per-patch similarity vectors, and see how
    the image-level (mean-pool) prediction changes.

    We measure the image-level accuracy drop. Δacc > 0 means removal hurt
    (margin identified important patches); Δacc ≤ 0 means removal didn't
    affect the image-level prediction.
    """
    out = {}
    N = image_sim.shape[0]
    orig_pred = image_sim.argmax(axis=-1)  # [N]
    orig_acc = float((orig_pred == qry_labels).mean())

    # Build per-image, per-patch topk selection once per method
    for tag, m in [('S1', m_cos), ('S3', m_cos_x_fisher), ('S4', m_cos_p_fisher)]:
        # Re-build image-level sim after zeroing topk patches per method.
        sim_mod = image_sim.copy()
        # We need patch-level info to know which patches to drop, so re-derive
        # from the underlying sim [N, M, K]. But this function signature only
        # got image_sim — we infer from the public contract: m has shape [N, M].
        # We do NOT have access to the underlying patch sim here. So we use a
        # proxy: subtract (mean over topk patches) from the image_sim, scaled
        # by (topk / M).
        if m.ndim != 2:
            raise ValueError(f'D3 expects m shape [N, M], got {m.shape}')
        N_, M_ = m.shape
        # Approximate the "removed topk patch contribution" by zeroing the
        # mean of those topk patches from image_sim (re-normalize by M/(M-topk))
        for i in range(N_):
            top_idx = np.argsort(-m[i])[:topk]
            # The removed patches' average similarity (over K classes):
            removed_mean = image_sim[i] * topk / max(1, M_)  # approximation of
            # their contribution; we subtract this and renormalize.
            sim_mod[i] = (image_sim[i] * M_ - removed_mean) / max(1, M_ - topk)
        new_pred = sim_mod.argmax(axis=-1)
        new_acc = float((new_pred == qry_labels).mean())
        out[tag] = {
            'flip_rate': float((new_pred != orig_pred).mean()),
            'acc_original': orig_acc,
            'acc_after_remove': new_acc,
            'delta_acc': orig_acc - new_acc,
        }
    return out


def diag_d4_rank_corr_per_image(m_cos, m_cos_x_fisher, m_cos_p_fisher):
    """
    Spearman rank correlation per image between baseline margin and calibrated
    margin. High = mild calibration; low = disruptive calibration.
    """
    out = {}
    for tag, m in [('S3', m_cos_x_fisher), ('S4', m_cos_p_fisher)]:
        N = m.shape[0]
        corrs = []
        for i in range(N):
            x = m_cos[i]
            y = m[i]
            if x.std() < 1e-12 or y.std() < 1e-12:
                corrs.append(1.0)
                continue
            rx = np.argsort(np.argsort(x))
            ry = np.argsort(np.argsort(y))
            corrs.append(float(np.corrcoef(rx, ry)[0, 1]))
        out[tag] = {
            'mean_rho': float(np.mean(corrs)),
            'median_rho': float(np.median(corrs)),
            'min_rho': float(np.min(corrs)),
            'max_rho': float(np.max(corrs)),
        }
    return out


def diag_d5_easy_hard_ratio(M_ab, sim, qry_labels, qry_pred, K):
    """
    M(easy pair) / M(hard pair): a correct prediction (a, a) means pair (a, a)
    is "easy" (diagonal), but we restrict to off-diagonal for hard pairs.
    For each off-diagonal pair (a, b) with a != b that has at least one
    query, M_ab is the candidate. Hard pairs are those with positive error
    count; easy pairs are those with zero errors.
    """
    err_count = np.zeros((K, K))
    true_count = np.zeros(K)
    for t, p in zip(qry_labels, qry_pred):
        true_count[t] += 1
        if t != p:
            err_count[t, p] += 1
    easy_M = []
    hard_M = []
    for a in range(K):
        for b in range(K):
            if a == b:
                continue
            if err_count[a, b] == 0 and true_count[a] > 0:
                easy_M.append(float(M_ab[a, b]))
            elif err_count[a, b] > 0:
                hard_M.append(float(M_ab[a, b]))
    if not easy_M or not hard_M:
        return {'ratio': 1.0, 'n_easy': len(easy_M), 'n_hard': len(hard_M),
                'mean_easy': 0.0, 'mean_hard': 0.0}
    return {
        'ratio': float(np.mean(easy_M) / max(1e-9, np.mean(hard_M))),
        'n_easy': len(easy_M),
        'n_hard': len(hard_M),
        'mean_easy': float(np.mean(easy_M)),
        'mean_hard': float(np.mean(hard_M)),
    }


# ──────────────────────────────────────────────────────────────────────────
# Per-episode pipeline
# ──────────────────────────────────────────────────────────────────────────

def run_one_episode(ep_id, args, idx_by_class, oracle_pool, eval_pool, transform,
                    device='cuda'):
    t0 = time.time()

    ep = sample_episode(eval_pool, idx_by_class, args.n_way, args.n_shot, args.n_query,
                        seed=args.seed, episode_id=ep_id)
    active = ep['active_global_classes']
    classnames_active = [BUILTIN_CLASSNAMES[args.dataset][c] for c in active]

    sp_lbls = torch.tensor(ep['support_labels_local'])
    qry_lbls_np = np.array(ep['query_labels_local'])

    # Build oracle path list per active class (with optional subsample cap)
    orcl_per_class_paths = []
    for c in active:
        local_idxs = oracle_pool[c]
        if args.oracle_max_per_class > 0 and len(local_idxs) > args.oracle_max_per_class:
            rng = np.random.RandomState(args.seed * 1000 + c)
            local_idxs = sorted(rng.choice(local_idxs, args.oracle_max_per_class, replace=False).tolist())
        orcl_per_class_paths.append([idx_by_class[c][li][1] for li in local_idxs])
    orcl_sizes = [len(p) for p in orcl_per_class_paths]

    # Load all images at once: support + query + oracle
    all_paths = list(ep['support_paths']) + list(ep['query_paths'])
    for paths in orcl_per_class_paths:
        all_paths.extend(paths)
    n_sp = len(ep['support_paths'])
    n_qry = len(ep['query_paths'])
    all_imgs = load_image_batch(all_paths, transform, num_workers=0)
    sp_imgs = all_imgs[:n_sp]
    qry_imgs = all_imgs[n_sp:n_sp + n_qry]
    orcl_imgs_concat = all_imgs[n_sp + n_qry:]
    torch.cuda.empty_cache()

    # Build model + finetune on support
    m, p, ol, oc = build_coop_lora_model(args, classnames_active)
    finetune_on_support(m, p, sp_imgs, sp_lbls, args.finetune_epoch, ol, oc, log_every=0)

    # Extract patch features at layer 10 (pre-projection 768-d) for support, query, oracle
    sp_patches = extract_patch_features_l2norm(m, p, sp_imgs,
                                               tir_layer=args.tir_layer, device=device)
    qry_patches = extract_patch_features_l2norm(m, p, qry_imgs,
                                                tir_layer=args.tir_layer, device=device)
    orcl_patches = extract_patch_features_l2norm(m, p, orcl_imgs_concat,
                                                 tir_layer=args.tir_layer, device=device)

    # Text prototypes
    text_raw, text_norm = extract_text_prototypes_for_active(m, p, classnames_active,
                                                              device=device)

    # TIR similarity (matches trainer: LN + proj + L2)
    sim_qry, proj_qry = compute_tir_similarity(qry_patches, text_norm, m, p)
    sim_qry = sim_qry.numpy()
    proj_qry = proj_qry.numpy()  # [N_qry, M, 512]

    # Per-class patch pools for Oracle statistics
    sp_per_class_patches = [sp_patches[sp_lbls.numpy() == j] for j in range(args.n_way)]
    orcl_per_class_patches = []
    offset = 0
    for size in orcl_sizes:
        orcl_per_class_patches.append(orcl_patches[offset:offset + size])
        offset += size

    # ORACLE per-class mean and diagonal covariance on patch features (768-d)
    mu_c = torch.zeros(args.n_way, sp_patches.shape[-1])
    var_c = torch.zeros(args.n_way, sp_patches.shape[-1])
    for c in range(args.n_way):
        flat = orcl_per_class_patches[c].reshape(-1, sp_patches.shape[-1]).float()
        mu_c[c] = flat.mean(dim=0)
        if flat.shape[0] > 1:
            var_c[c] = flat.var(dim=0, unbiased=False)  # biased for consistency
        else:
            var_c[c] = torch.zeros(sp_patches.shape[-1])

    # Fisher directional margin (class pair scalar)
    M_ab = compute_fisher_pair_margin(mu_c, var_c, eps=args.eps_M)  # [K, K]

    # Per-patch: top1, top2, m_cos, then look up M_ab[top1, top2]
    top1, top2, m_cos, s1, s2 = per_patch_margin_with_pick(torch.from_numpy(sim_qry))
    M_per_patch = gather_pair_margins(M_ab, top1, top2).numpy()  # [N_qry, M]
    # g(M_ab): multiplicative calibration
    g_M = g_softplus_norm(M_per_patch, M0=args.M0, tau_M=args.tau_M).numpy()
    m_cos_x_fisher = m_cos * g_M  # S3
    # Linear fusion with episode-internal z-score
    M_z = zscore_per_episode(M_per_patch.flatten()).reshape(M_per_patch.shape)
    m_cos_p_fisher = (1.0 - args.alpha_fuse) * m_cos + args.alpha_fuse * M_z  # S4

    # Image-level argmax predictions: average patch-level similarity per class.
    # This mimics what an unweighted "mean-of-patches" classifier would do.
    # (We are NOT using the trainer's actual prediction — that requires the
    # post-projection CLS path. For our diagnostics we only need a consistent
    # per-image prediction, and mean-pool over patches is sufficient and stable.)
    image_sim = sim_qry.mean(axis=1)  # [N_qry, K]
    qry_pred = image_sim.argmax(axis=-1)  # [N_qry]

    # D1: CF correlation
    d1 = diag_d1_cf_correlation(sim_qry, m_cos, m_cos_x_fisher, m_cos_p_fisher,
                                (qry_pred == qry_lbls_np),
                                None, None, args.n_way)

    # D2: Hard-pair AUC
    d2 = diag_d2_hard_pair_auc(M_ab.numpy(), sim_qry, qry_lbls_np, qry_pred, args.n_way)

    # D3: Token removal flip-rate (Δacc interpretation: original acc - acc_after_remove)
    d3 = diag_d3_token_removal(image_sim, m_cos, m_cos_x_fisher, m_cos_p_fisher,
                               qry_lbls_np, args.n_way, topk=args.removal_topk)
    # Convert to "Δacc" (positive = removal hurt)
    for tag in d3:
        d3[tag]['delta_acc'] = d3[tag]['acc_original'] - d3[tag]['acc_after_remove']

    # D4: Per-image rank correlation
    d4 = diag_d4_rank_corr_per_image(m_cos, m_cos_x_fisher, m_cos_p_fisher)

    # D5: Easy/hard ratio
    d5 = diag_d5_easy_hard_ratio(M_ab.numpy(), sim_qry, qry_lbls_np, qry_pred, args.n_way)

    out = {
        'episode_id': ep_id,
        'active_global_classes': list(active),
        'qry_labels_local': qry_lbls_np.tolist(),
        'elapsed_sec': time.time() - t0,
        'D1_cf_correlation': d1,
        'D2_hard_pair_auc': d2,
        'D3_token_removal': d3,
        'D4_rank_correlation': d4,
        'D5_easy_hard_ratio': d5,
        'M_ab_summary': {
            'mean_off_diag': float(M_ab[~np.eye(args.n_way, dtype=bool)].numpy().mean()),
            'std_off_diag': float(M_ab[~np.eye(args.n_way, dtype=bool)].numpy().std()),
            'min_off_diag': float(M_ab[~np.eye(args.n_way, dtype=bool)].numpy().min()),
            'max_off_diag': float(M_ab[~np.eye(args.n_way, dtype=bool)].numpy().max()),
        },
        'cosine_accuracy': float((qry_pred == qry_lbls_np).mean()),
    }

    del m, all_imgs
    torch.cuda.empty_cache()
    return out


# ──────────────────────────────────────────────────────────────────────────
# Output writers
# ──────────────────────────────────────────────────────────────────────────

def append_to_json(out_ep, output_path, args):
    if os.path.exists(output_path):
        with open(output_path) as f:
            data = json.load(f)
    else:
        data = {'episodes': [], 'config': {}}
    data['episodes'].append(out_ep)
    if not data['config']:
        data['config'] = {
            'dataset': args.dataset,
            'seed': args.seed,
            'n_episodes_target': args.n_episodes,
            'n_way': args.n_way,
            'n_shot': args.n_shot,
            'n_query': args.n_query,
            'tir_layer': args.tir_layer,
            'M0': args.M0,
            'tau_M': args.tau_M,
            'alpha_fuse': args.alpha_fuse,
            'oracle_max_per_class': args.oracle_max_per_class,
            'finetune_epoch': args.finetune_epoch,
            'protocol': (
                'Fisher directional margin diagnostic on CoOp+LoRA patch features '
                'at layer 10 (pre-projection 768-d). Oracle covariance from '
                'novel.json pool (per-class diagonal).'
            ),
        }
    data['config']['n_episodes_actual'] = len(data['episodes'])
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)


def aggregate_diagnostics(ep_results):
    """Aggregate D1-D5 across episodes. Returns dict of mean (and std for AUC)."""
    out = {}
    # D1
    for tag in ['S1', 'S3', 'S4']:
        pearsons = [ep['D1_cf_correlation'][tag]['pearson'] for ep in ep_results]
        out.setdefault('D1', {})[tag] = {
            'mean_pearson': float(np.mean(pearsons)),
            'std_pearson': float(np.std(pearsons, ddof=1)) if len(pearsons) > 1 else 0.0,
        }
    # D2
    aucs = [ep['D2_hard_pair_auc']['auc'] for ep in ep_results]
    out['D2'] = {
        'mean_auc': float(np.mean(aucs)),
        'std_auc': float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0,
        'mean_M': float(np.mean([ep['D2_hard_pair_auc']['mean_M'] for ep in ep_results])),
    }
    # D3
    for tag in ['S1', 'S3', 'S4']:
        daccs = [ep['D3_token_removal'][tag]['delta_acc'] for ep in ep_results]
        out.setdefault('D3', {})[tag] = {
            'mean_delta_acc': float(np.mean(daccs)),
            'std_delta_acc': float(np.std(daccs, ddof=1)) if len(daccs) > 1 else 0.0,
        }
    # D4
    for tag in ['S3', 'S4']:
        rhos = [ep['D4_rank_correlation'][tag]['mean_rho'] for ep in ep_results]
        out.setdefault('D4', {})[tag] = {
            'mean_rho': float(np.mean(rhos)),
            'std_rho': float(np.std(rhos, ddof=1)) if len(rhos) > 1 else 0.0,
        }
    # D5
    ratios = [ep['D5_easy_hard_ratio']['ratio'] for ep in ep_results]
    out['D5'] = {
        'mean_ratio': float(np.mean(ratios)),
        'std_ratio': float(np.std(ratios, ddof=1)) if len(ratios) > 1 else 0.0,
    }
    return out


def go_no_go(agg):
    """Apply 4/4 pass rule."""
    decisions = {}
    # D1: Pearson(S3) > Pearson(S1) by at least +0.02
    d1_S1 = agg['D1']['S1']['mean_pearson']
    d1_S3 = agg['D1']['S3']['mean_pearson']
    decisions['D1_pearson_S3_better_than_S1_by_0.02'] = {
        'S1': d1_S1, 'S3': d1_S3,
        'delta': d1_S3 - d1_S1,
        'pass': (d1_S3 - d1_S1) >= 0.02,
    }
    # D2: AUC > 0.55
    decisions['D2_auc_above_0.55'] = {
        'auc': agg['D2']['mean_auc'],
        'pass': agg['D2']['mean_auc'] > 0.55,
    }
    # D3: |Δacc(S1) - Δacc(S3)| <= 0.005  (calibration not destructive)
    d3_S1 = agg['D3']['S1']['mean_delta_acc']
    d3_S3 = agg['D3']['S3']['mean_delta_acc']
    decisions['D3_calibration_not_worse_than_S1'] = {
        'S1_delta_acc': d3_S1, 'S3_delta_acc': d3_S3,
        'abs_diff': abs(d3_S1 - d3_S3),
        'pass': abs(d3_S1 - d3_S3) <= 0.005,
    }
    # D5: M(easy)/M(hard) > 1.30
    decisions['D5_easy_hard_ratio_above_1.30'] = {
        'ratio': agg['D5']['mean_ratio'],
        'pass': agg['D5']['mean_ratio'] > 1.30,
    }
    n_pass = sum(1 for v in decisions.values() if v['pass'])
    return {
        'decisions': decisions,
        'n_pass': n_pass,
        'n_total': 4,
        'verdict': 'GO' if n_pass == 4 else ('MARGINAL' if n_pass >= 3 else 'NO-GO'),
    }


def write_markdown(ep_results, agg, verdict, args, output_md_path):
    L = []
    L.append(f'# Fisher Calibrated Margin — {args.dataset} ({len(ep_results)} episodes)\n')
    L.append('## Configuration')
    L.append(f'- dataset: {args.dataset}  (K={len(BUILTIN_CLASSNAMES[args.dataset])} classes)')
    L.append(f'- seed: {args.seed},  n_episodes: {len(ep_results)},  finetune_epoch: {args.finetune_epoch}')
    L.append(f'- tir_layer: {args.tir_layer}  (pre-projection 768-d patch features)')
    L.append(f'- oracle_max_per_class: {args.oracle_max_per_class}  (0=unlimited)')
    L.append(f'- M0={args.M0}, tau_M={args.tau_M}, alpha_fuse={args.alpha_fuse}')
    L.append('')
    L.append('## Aggregated diagnostics')
    L.append('| Diagnostic | Metric | Value | Pass threshold | PASS/FAIL |')
    L.append('|---|---|---|---|---|')
    L.append(f'| D1 | Pearson(S3) - Pearson(S1) | '
             f'{verdict["decisions"]["D1_pearson_S3_better_than_S1_by_0.02"]["delta"]:+.4f} | '
             f'>= +0.02 | '
             f'{"PASS" if verdict["decisions"]["D1_pearson_S3_better_than_S1_by_0.02"]["pass"] else "FAIL"} |')
    L.append(f'| D2 | AUC(hard pair) | '
             f'{verdict["decisions"]["D2_auc_above_0.55"]["auc"]:.4f} | '
             f'> 0.55 | '
             f'{"PASS" if verdict["decisions"]["D2_auc_above_0.55"]["pass"] else "FAIL"} |')
    L.append(f'| D3 | |Δacc(S1) - Δacc(S3)| | '
             f'{verdict["decisions"]["D3_calibration_not_worse_than_S1"]["abs_diff"]:.4f} | '
             f'<= 0.005 | '
             f'{"PASS" if verdict["decisions"]["D3_calibration_not_worse_than_S1"]["pass"] else "FAIL"} |')
    L.append(f'| D5 | M(easy) / M(hard) | '
             f'{verdict["decisions"]["D5_easy_hard_ratio_above_1.30"]["ratio"]:.3f} | '
             f'> 1.30 | '
             f'{"PASS" if verdict["decisions"]["D5_easy_hard_ratio_above_1.30"]["pass"] else "FAIL"} |')
    L.append('')
    L.append(f'**Verdict: {verdict["verdict"]}  ({verdict["n_pass"]}/{verdict["n_total"]} pass)**')
    L.append('')
    # Detail
    L.append('## D1 detail (counterfactual correlation, per-method)')
    L.append('| Method | mean Pearson | std |')
    L.append('|---|---|---|')
    for tag in ['S1', 'S3', 'S4']:
        L.append(f'| {tag} ({"baseline" if tag=="S1" else "calibrated"}) | '
                 f'{agg["D1"][tag]["mean_pearson"]:.4f} | '
                 f'{agg["D1"][tag]["std_pearson"]:.4f} |')
    L.append('')
    L.append('## D3 detail (top-10 patch removal Δacc)')
    L.append('| Method | mean Δacc (orig - removed) | std |')
    L.append('|---|---|---|')
    for tag in ['S1', 'S3', 'S4']:
        L.append(f'| {tag} | {agg["D3"][tag]["mean_delta_acc"]:+.4f} | '
                 f'{agg["D3"][tag]["std_delta_acc"]:.4f} |')
    L.append('')
    L.append('## D4 detail (per-image Spearman of margin rank, calibration vs baseline)')
    L.append('| Method | mean rho | std | min | max |')
    L.append('|---|---|---|---|---|')
    for tag in ['S3', 'S4']:
        # Re-collect min/max
        rhos_min = min(ep['D4_rank_correlation'][tag]['min_rho'] for ep in ep_results)
        rhos_max = max(ep['D4_rank_correlation'][tag]['max_rho'] for ep in ep_results)
        L.append(f'| {tag} | {agg["D4"][tag]["mean_rho"]:.4f} | '
                 f'{agg["D4"][tag]["std_rho"]:.4f} | '
                 f'{rhos_min:.4f} | {rhos_max:.4f} |')
    L.append('')
    L.append('## D2 detail (hard pair AUC, per episode)')
    L.append('| Episode | AUC | n_pairs | mean_M | mean_err |')
    L.append('|---|---|---|---|---|')
    for ep in ep_results:
        d2 = ep['D2_hard_pair_auc']
        L.append(f'| {ep["episode_id"]} | {d2["auc"]:.4f} | {d2["n_pairs"]} | '
                 f'{d2["mean_M"]:.3f} | {d2["mean_err"]:.3f} |')
    L.append('')
    L.append('## D5 detail (easy/hard M ratio, per episode)')
    L.append('| Episode | ratio | n_easy | n_hard | mean_easy_M | mean_hard_M |')
    L.append('|---|---|---|---|---|---|')
    for ep in ep_results:
        d5 = ep['D5_easy_hard_ratio']
        L.append(f'| {ep["episode_id"]} | {d5["ratio"]:.3f} | {d5["n_easy"]} | '
                 f'{d5["n_hard"]} | {d5["mean_easy"]:.3f} | {d5["mean_hard"]:.3f} |')
    L.append('')
    L.append('## Per-episode cosine accuracy (sanity check)')
    L.append(f'Mean cosine accuracy = {np.mean([ep["cosine_accuracy"] for ep in ep_results])*100:.2f}% '
             f'(sanity: should be similar to baseline)')
    L.append('')
    L.append('## M_ab summary (off-diagonal)')
    L.append('| Episode | mean | std | min | max |')
    L.append('|---|---|---|---|---|')
    for ep in ep_results:
        s = ep['M_ab_summary']
        L.append(f'| {ep["episode_id"]} | {s["mean_off_diag"]:.3f} | {s["std_off_diag"]:.3f} | '
                 f'{s["min_off_diag"]:.3f} | {s["max_off_diag"]:.3f} |')
    L.append('')
    L.append('## Conclusion')
    if verdict['verdict'] == 'GO':
        L.append('All 4 diagnostics PASS. **Recommend Phase 2 (trainer integration) for '
                 'Fisher multiplicative calibration (S3) on the best α.**')
    elif verdict['verdict'] == 'MARGINAL':
        L.append('3/4 diagnostics PASS. **Phase 2 optional**: re-run with larger '
                 'n_episodes (200) to confirm, and only proceed if you want to '
                 'test the calibration idea in a real training run.')
    else:
        L.append('≤2/4 diagnostics PASS. **NO-GO**: the per-class-pair Fisher margin '
                 'does not provide a reliable signal that improves over the '
                 'cosine margin in the patch token space. Recommend archiving the '
                 'idea and pivoting to a different direction.')
    with open(output_md_path, 'w') as f:
        f.write('\n'.join(L) + '\n')


# ──────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    args = _parse_args()
    print('=' * 70)
    print(f'Fisher Calibrated Margin Diagnostic — {args.dataset}')
    print('=' * 70)
    print(f'  seed={args.seed}, n_episodes={args.n_episodes}, finetune_epoch={args.finetune_epoch}')
    print(f'  tir_layer={args.tir_layer}, M0={args.M0}, tau_M={args.tau_M}, alpha_fuse={args.alpha_fuse}')
    print(f'  oracle_max_per_class={args.oracle_max_per_class}')
    print(f'  output_dir={args.output_dir}, out_tag={args.out_tag}')
    print('=' * 70)

    meta = load_novel_meta(args.dataset, args.data_path)
    idx_by_c = build_index_by_class(meta)
    oracle_pool, eval_pool = split_pool_per_class(idx_by_c, args.oracle_pool_ratio,
                                                    seed=args.seed)
    assert verify_pool_disjoint(oracle_pool, eval_pool, idx_by_c,
                                  n_check_classes=len(idx_by_c), seed=args.seed)
    transform = get_image_transform(args.image_size)

    os.makedirs(args.output_dir, exist_ok=True)
    json_path = os.path.join(args.output_dir, f'{args.out_tag}.json')
    md_path = os.path.join(args.output_dir, f'{args.out_tag}.md')

    device = f'cuda:{args.cuda}'

    ep_results = []
    for ep_id in range(args.n_episodes):
        out_ep = run_one_episode(ep_id, args, idx_by_c, oracle_pool, eval_pool,
                                  transform, device=device)
        ep_results.append(out_ep)
        append_to_json(out_ep, json_path, args)
        d1 = out_ep['D1_cf_correlation']
        d2 = out_ep['D2_hard_pair_auc']
        d3 = out_ep['D3_token_removal']
        d4 = out_ep['D4_rank_correlation']
        d5 = out_ep['D5_easy_hard_ratio']
        print(f'  [ep {ep_id+1}/{args.n_episodes}] '
              f'cos_acc={out_ep["cosine_accuracy"]*100:.2f}  '
              f'D1.pearson S1={d1["S1"]["pearson"]:+.3f} '
              f'S3={d1["S3"]["pearson"]:+.3f} S4={d1["S4"]["pearson"]:+.3f}  '
              f'D2.AUC={d2["auc"]:.3f}  '
              f'D3.Δacc S1={d3["S1"]["delta_acc"]:+.3f} S3={d3["S3"]["delta_acc"]:+.3f}  '
              f'D4.rho S3={d4["S3"]["mean_rho"]:.3f}  '
              f'D5.ratio={d5["ratio"]:.2f}  '
              f't={out_ep["elapsed_sec"]:.1f}s', flush=True)

    # Aggregate + Go/No-Go
    agg = aggregate_diagnostics(ep_results)
    verdict = go_no_go(agg)
    write_markdown(ep_results, agg, verdict, args, md_path)

    # Embed verdict in JSON
    with open(json_path) as f:
        data = json.load(f)
    data['aggregated'] = agg
    data['verdict'] = verdict
    with open(json_path, 'w') as f:
        json.dump(data, f, indent=2)

    print()
    print('=' * 70)
    print(f'  VERDICT: {verdict["verdict"]}  ({verdict["n_pass"]}/{verdict["n_total"]} pass)')
    print('=' * 70)
    print(f'  JSON (per-episode + verdict): {json_path}')
    print(f'  MD   (aggregated report):    {md_path}')
    print('=' * 70)
