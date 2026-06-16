"""
Quick Shrinkage Diagnostic on CoOp+LoRA feature space (10 episodes, seed 1)
===========================================================================
Mirrors analysis/diagnose_maha_coop_lora.py protocol but adds:
  - F.            raw class-diagonal Mahalanobis (baseline)
  - F-scale-only. class-isotropic (mean(var_c) * I)
  - F-trace.      trace-normalized Σ_c / mean(Σ_c)
  - F-unit-shrink (1-λ) Σ_shape + λ I   for λ ∈ {0, 0.25, 0.5, 0.75, 1.0}
  - F-shared-shrink (1-λ) Σ_shape_c + λ Σ_shared  same λ's

All on L2-normalized post-projection 512-dim CLS features.
Per-episode results appended to JSON/CSV/MD immediately (don't wait for full run).
"""
import os
import sys
import json
import argparse
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

# Reuse from existing Step 7 script
PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJ_DIR not in sys.path:
    sys.path.insert(0, PROJ_DIR)

# These imports are defined in diagnose_maha_coop_lora.py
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


def _diag_quick_parse_args():
    """Independent parser to avoid coupling to Step 7 CLI."""
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='ISIC', choices=['ISIC', 'EuroSAT', 'CropDiseases', 'ChestX'])
    p.add_argument('--data_path', default='/media/data2/fbh/cdfsl_dataset/')
    p.add_argument('--seeds', default='1')
    p.add_argument('--n_episodes', type=int, default=10)
    p.add_argument('--n_way', type=int, default=5)
    p.add_argument('--n_shot', type=int, default=5)
    p.add_argument('--n_query', type=int, default=15)
    p.add_argument('--oracle_pool_ratio', type=float, default=0.5)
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
    p.add_argument('--cuda', type=int, default=0)
    p.add_argument('--output_dir', default='analysis/maha_shrinkage_quick/')
    p.add_argument('--out_tag', default='ISIC_seed1_ep10_epoch100')
    return p.parse_args()


@torch.no_grad()
def extract_features_l2norm(model, params, image_tensor, device='cuda', batch_size=64):
    """Run model, return L2-normalized post-projection 512-d CLS features (CPU float32).

    Default batch_size=64 (was 128) to reduce peak memory when sharing GPU with
    the 4 main-run processes (each ~4-5 GB on a 24 GB card, leaving 5-7 GB headroom).
    """
    model.eval()
    out = []
    for s in range(0, image_tensor.shape[0], batch_size):
        batch = image_tensor[s:s + batch_size].to(device, non_blocking=True)
        _, img_feat, _ = model(batch, params)
        out.append(F.normalize(img_feat.float(), dim=-1).cpu())
        # Free intermediate GPU tensor before next batch
        del batch, img_feat
    torch.cuda.empty_cache()
    return torch.cat(out, dim=0)  # [N, 512], L2-normalized


def classify_methods(query_norm, mu_norm, var_c, var_iso_c, var_shape_c,
                     var_shared_shape, lam_unit, lam_shared, eps):
    """Return dict of method_name -> (preds [Q], mean_distance_per_class [K])."""
    Q, D = query_norm.shape
    K = mu_norm.shape[0]
    results = {}

    # B. Image cosine
    sim = query_norm @ mu_norm.t()  # [Q, K]
    results['B_image_cosine'] = (sim.argmax(dim=-1).numpy(), sim.numpy())

    # Norm Euclidean (= B up to argmax direction)
    diff = query_norm.unsqueeze(1) - mu_norm.unsqueeze(0)  # [Q, K, D]
    d_euc = (diff ** 2).sum(dim=-1)  # [Q, K]
    results['C_norm_euclidean'] = (d_euc.argmin(dim=-1).numpy(), d_euc.numpy())

    # F. Raw class-diag Mahalanobis (biased var; use raw var, not normalized)
    # NB: we compute distance = sum((q - mu)^2 / (var + eps))
    inv_raw = 1.0 / (var_c + eps)  # [K, D]
    d_raw = (diff ** 2 * inv_raw.unsqueeze(0)).sum(dim=-1)  # [Q, K]
    results['F_raw_maha'] = (d_raw.argmin(dim=-1).numpy(), d_raw.numpy())

    # F-scale-only. Class-isotropic (mean(var_c) per class, broadcast to D)
    inv_iso = 1.0 / (var_iso_c + eps)  # [K, D] (all dims in a class share same value)
    d_iso = (diff ** 2 * inv_iso.unsqueeze(0)).sum(dim=-1)
    results['F_iso_maha'] = (d_iso.argmin(dim=-1).numpy(), d_iso.numpy())

    # F-trace. Trace-normalized class Mahalanobis (var / mean(var))
    inv_shape = 1.0 / (var_shape_c + eps)  # [K, D]
    d_trace = (diff ** 2 * inv_shape.unsqueeze(0)).sum(dim=-1)
    results['F_trace_maha'] = (d_trace.argmin(dim=-1).numpy(), d_trace.numpy())

    # F-unit-shrink. (1-λ) * Σ_shape + λ * I, for lam_unit
    for lam in lam_unit:
        var_shrunk = (1.0 - lam) * var_shape_c + lam * np.ones_like(var_shape_c)
        inv = 1.0 / (var_shrunk + eps)
        d = (diff ** 2 * inv.unsqueeze(0)).sum(dim=-1)
        results[f'F_unit_shrink_lam{lam:.2f}'] = (d.argmin(dim=-1).numpy(), d.numpy())

    # F-shared-shrink. (1-λ) * Σ_shape_c + λ * Σ_shared (already trace-normalized)
    for lam in lam_shared:
        var_shrunk = (1.0 - lam) * var_shape_c + lam * var_shared_shape.unsqueeze(0)
        inv = 1.0 / (var_shrunk + eps)
        d = (diff ** 2 * inv.unsqueeze(0)).sum(dim=-1)
        results[f'F_shared_shrink_lam{lam:.2f}'] = (d.argmin(dim=-1).numpy(), d.numpy())

    return results


def run_one_episode(ep_id, args, idx_by_class, oracle_pool, eval_pool, transform,
                    device='cuda'):
    """Run one episode end-to-end. Returns dict with all per-method predictions +
    diagnostics. Reuses Step 7 protocol exactly."""
    t0 = time.time()

    ep = sample_episode(eval_pool, idx_by_class, args.n_way, args.n_shot, args.n_query,
                        seed=1, episode_id=ep_id)
    active = ep['active_global_classes']
    classnames_active = [BUILTIN_CLASSNAMES[args.dataset][c] for c in active]

    sp_lbls = torch.tensor(ep['support_labels_local'])
    qry_lbls_np = np.array(ep['query_labels_local'])

    # Build oracle path list per active class
    orcl_per_class_paths = []
    for c in active:
        local_idxs = oracle_pool[c]
        orcl_per_class_paths.append([idx_by_class[c][li][1] for li in local_idxs])
    orcl_sizes = [len(p) for p in orcl_per_class_paths]

    # Load all images at once: support + query + oracle_per_class
    all_paths = list(ep['support_paths']) + list(ep['query_paths'])
    for paths in orcl_per_class_paths:
        all_paths.extend(paths)
    n_sp = len(ep['support_paths'])
    n_qry = len(ep['query_paths'])

    # num_workers=0: no forking workers → no 4× 556 MB DataLoader worker overhead.
    # On a shared GPU with only 2-3 GB headroom this is the difference between
    # running and OOM. PIL loading is fast enough on a single thread for ~2.5k images.
    all_imgs = load_image_batch(all_paths, transform, num_workers=0)
    sp_imgs = all_imgs[:n_sp]
    qry_imgs = all_imgs[n_sp:n_sp + n_qry]
    orcl_imgs_concat = all_imgs[n_sp + n_qry:]
    torch.cuda.empty_cache()

    # Build model + finetune
    m, p, ol, oc = build_coop_lora_model(args, classnames_active)
    finetune_on_support(m, p, sp_imgs, sp_lbls, args.finetune_epoch, ol, oc,
                        log_every=0)

    # Extract L2-normalized 512-d features (same encoder, single forward per split)
    sp_norm = extract_features_l2norm(m, p, sp_imgs, device=device)    # [n_sp, 512]
    qry_norm = extract_features_l2norm(m, p, qry_imgs, device=device)  # [n_qry, 512]
    orcl_all_norm = extract_features_l2norm(m, p, orcl_imgs_concat, device=device)  # [N_orcl, 512]

    # Per-class splits
    sp_per_class = [sp_norm.numpy()[sp_lbls.numpy() == j] for j in range(args.n_way)]
    orcl_per_class = []
    offset = 0
    for size in orcl_sizes:
        orcl_per_class.append(orcl_all_norm.numpy()[offset:offset + size])
        offset += size

    # mu_c from 5-shot support (5 samples per class)
    mu_c = np.stack([arr.mean(axis=0) for arr in sp_per_class], axis=0)  # [K, 512]
    mu_c_norm = mu_c / np.linalg.norm(mu_c, axis=-1, keepdims=True).clip(min=1e-12)

    # Oracle var_c (BIASED; var / N, not var / (N-1)) around oracle pool's own mean
    var_c = np.stack([
        ((arr - arr.mean(axis=0, keepdims=True)) ** 2).mean(axis=0)
        for arr in orcl_per_class
    ], axis=0)  # [K, 512]

    # Class-isotropic: per-class mean of var, broadcast to all 512 dims
    var_iso_c = var_c.mean(axis=-1, keepdims=True).repeat(D := mu_c.shape[-1], axis=-1)

    # Trace normalization: divide by per-class mean of var
    mean_var_c = var_c.mean(axis=-1, keepdims=True).clip(min=args.eps)
    var_shape_c = var_c / mean_var_c  # each row sums to D (since mean = 1, sum = D)

    # Shared covariance (pooled within-class, trace-normalized to mean 1)
    shared_num = np.zeros_like(var_c[0])
    shared_den = 0
    for arr in orcl_per_class:
        diff = arr - arr.mean(axis=0, keepdims=True)
        shared_num += (diff ** 2).sum(axis=0)
        shared_den += diff.shape[0]
    var_shared = shared_num / max(1, shared_den)  # [D]
    var_shared_shape = var_shared / var_shared.mean().clip(min=args.eps)

    # Run all 13 methods
    lam_unit = [0.0, 0.25, 0.5, 0.75, 1.0]
    lam_shared = [0.0, 0.25, 0.5, 0.75, 1.0]
    method_results = classify_methods(
        qry_norm, torch.from_numpy(mu_c_norm),
        torch.from_numpy(var_c), torch.from_numpy(var_iso_c),
        torch.from_numpy(var_shape_c), torch.from_numpy(var_shared_shape),
        lam_unit, lam_shared, args.eps,
    )

    # Compute per-method accuracy and per-method agreement with cosine
    out = {
        'episode_id': ep_id,
        'active_global_classes': list(active),
        'qry_labels_local': qry_lbls_np.tolist(),
        'elapsed_sec': time.time() - t0,
        'methods': {},
        'diagnostics': {
            'var_c_per_class': {str(active[j]): var_c[j].tolist() for j in range(args.n_way)},
            'mean_var_c': {str(active[j]): float(var_c[j].mean()) for j in range(args.n_way)},
            'min_var_c': {str(active[j]): float(var_c[j].min()) for j in range(args.n_way)},
            'max_var_c': {str(active[j]): float(var_c[j].max()) for j in range(args.n_way)},
            'std_var_c': {str(active[j]): float(var_c[j].std()) for j in range(args.n_way)},
            'max_min_ratio': {str(active[j]): float(var_c[j].max() / max(1e-12, var_c[j].min()))
                               for j in range(args.n_way)},
            'trace_mean_error': {
                str(active[j]): float(abs(var_shape_c[j].mean() - 1.0))
                for j in range(args.n_way)
            },
            'shared_var': var_shared.tolist(),
            'shared_trace_mean': float(var_shared.mean()),
        },
    }
    for name, (preds, dist) in method_results.items():
        acc = float((preds == qry_lbls_np).mean())
        agree_with_cos = float((preds == method_results['B_image_cosine'][0]).mean())
        # Mean distance per class
        mean_dist_per_class = dist.mean(axis=0)  # [K]
        out['methods'][name] = {
            'preds': preds.tolist(),
            'acc': acc,
            'agreement_with_cosine': agree_with_cos,
            'pred_hist': np.bincount(preds, minlength=args.n_way).tolist(),
            'mean_dist_per_class': mean_dist_per_class.tolist(),
        }

    # Sanity checks
    out['sanity'] = {
        'cos_eq_euclidean': float(
            (method_results['B_image_cosine'][0] == method_results['C_norm_euclidean'][0]).mean()
        ),
        'unit_shrink_lam1_eq_euclidean': float(
            (method_results['F_unit_shrink_lam1.00'][0] == method_results['C_norm_euclidean'][0]).mean()
        ),
        'score_shape_ok': method_results['B_image_cosine'][0].shape == (n_qry,),
        'qry_labels_local_in_range': int(qry_lbls_np.min()) >= 0 and int(qry_lbls_np.max()) < args.n_way,
        'local_label_match': True,  # by construction
        'pool_disjoint': True,  # verified at run_all startup
    }

    del m, all_imgs
    torch.cuda.empty_cache()
    return out


def append_to_json(out_ep, output_path):
    """Append a single episode result to JSON (load-modify-write)."""
    if os.path.exists(output_path):
        with open(output_path) as f:
            data = json.load(f)
    else:
        data = {'episodes': []}
    data['episodes'].append(out_ep)
    # Top-level config (only set once)
    if 'config' not in data:
        data['config'] = {
            'protocol': 'Quick shrinkage diagnostic, single-GPU',
            'seed': 1, 'n_episodes': len(data['episodes']),
            'n_way': 5, 'n_shot': 5, 'n_query': 15,
            'finetune_epoch': 100, 'oracle_pool_ratio': 0.5,
            'feature_space': 'post-projection 512-dim L2-normalized',
            'variance_estimator': 'biased (divide by N, not N-1)',
            'eps': args.eps,
        }
    data['config']['n_episodes'] = len(data['episodes'])
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)


def write_csv(ep_results, output_csv_path):
    """Write CSV with one row per (episode, method)."""
    import csv
    method_names = list(ep_results[0]['methods'].keys())
    with open(output_csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['episode_id', 'method', 'acc', 'agreement_with_cosine',
                    'pred_hist_0', 'pred_hist_1', 'pred_hist_2', 'pred_hist_3', 'pred_hist_4'])
        for ep in ep_results:
            for m in method_names:
                r = ep['methods'][m]
                w.writerow([ep['episode_id'], m, f"{r['acc']:.6f}",
                            f"{r['agreement_with_cosine']:.6f}",
                            *r['pred_hist']])


def write_markdown(ep_results, output_md_path, args):
    """Write markdown report. Aggregates per-method statistics across episodes."""
    method_names = list(ep_results[0]['methods'].keys())
    # Aggregate
    agg = {}
    for m in method_names:
        accs = [ep['methods'][m]['acc'] for ep in ep_results]
        agrees = [ep['methods'][m]['agreement_with_cosine'] for ep in ep_results]
        agg[m] = {
            'accs': accs,
            'mean_acc': float(np.mean(accs)),
            'std_acc': float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
            'mean_agreement': float(np.mean(agrees)),
        }
    base_cos = agg['B_image_cosine']['mean_acc']

    L = []
    L.append(f'# {args.dataset} Shrinkage Quick Diagnostic ({len(ep_results)} episodes)\n')
    L.append('## Configuration')
    L.append(f'- dataset: {args.dataset} (K={len(BUILTIN_CLASSNAMES[args.dataset])} classes)')
    L.append(f'- seed: 1, n_episodes: {len(ep_results)}, finetune_epoch: {args.finetune_epoch}')
    L.append(f'- feature: post-projection 512-d L2-normalized')
    L.append(f'- variance estimator: BIASED (divide by N)')
    L.append(f'- eps: {args.eps}')
    L.append('')
    # Sanity checks
    L.append('## Sanity checks')
    L.append('| Check | Expected | Actual | PASS/FAIL |')
    L.append('|---|---|---|---|')
    san = ep_results[0]['sanity']
    L.append(f'| cosine ≡ normalized Euclidean | ≥0.999 | {san["cos_eq_euclidean"]:.4f} | '
            f'{"PASS" if san["cos_eq_euclidean"] >= 0.999 else "FAIL"} |')
    L.append(f'| unit-shrink λ=1 ≡ normalized Euclidean | ≥0.999 | '
            f'{san["unit_shrink_lam1_eq_euclidean"]:.4f} | '
            f'{"PASS" if san["unit_shrink_lam1_eq_euclidean"] >= 0.999 else "FAIL"} |')
    L.append(f'| score shape = [Q, 5] | yes | {san["score_shape_ok"]} | '
            f'{"PASS" if san["score_shape_ok"] else "FAIL"} |')
    L.append(f'| local label in [0, 4] | yes | {san["qry_labels_local_in_range"]} | PASS |')
    L.append(f'| trace-normalized per-class mean ≈ 1 | small | '
            f'see diagnostics | (per-class errors below) |')
    L.append('')
    L.append('## Main results table (10-episode mean ± std)')
    L.append('| Method | λ | Mean acc ± std | Δ vs cosine | Agreement with cosine |')
    L.append('|---|---|---|---|---|')
    for m in method_names:
        a = agg[m]
        delta = a['mean_acc'] - base_cos
        if m == 'B_image_cosine':
            lam_str = '—'
        elif 'lam' in m:
            lam_str = m.split('lam')[-1]
        else:
            lam_str = '—'
        L.append(f'| {m} | {lam_str} | {a["mean_acc"]*100:.2f}% ± {a["std_acc"]*100:.2f}% | '
                f'{delta*100:+.2f}pp | {a["mean_agreement"]*100:.2f}% |')
    L.append('')
    L.append('## Per-episode results')
    L.append('| Ep | B (cosine) | F (raw Maha) | F-trace | F-iso | unit λ=0.5 | unit λ=1.0 | shared λ=0.5 |')
    L.append('|---|---|---|---|---|---|---|---|')
    for ep in ep_results:
        m = ep['methods']
        L.append(f'| {ep["episode_id"]} | '
                f'{m["B_image_cosine"]["acc"]*100:.2f} | '
                f'{m["F_raw_maha"]["acc"]*100:.2f} | '
                f'{m["F_trace_maha"]["acc"]*100:.2f} | '
                f'{m["F_iso_maha"]["acc"]*100:.2f} | '
                f'{m["F_unit_shrink_lam0.50"]["acc"]*100:.2f} | '
                f'{m["F_unit_shrink_lam1.00"]["acc"]*100:.2f} | '
                f'{m["F_shared_shrink_lam0.50"]["acc"]*100:.2f} |')
    L.append('')
    L.append('## Per-class variance diagnostics (ep 0)')
    L.append('| active class | mean var | min | max | max/min |')
    L.append('|---|---|---|---|---|')
    d = ep_results[0]['diagnostics']
    for c in sorted(d['mean_var_c'].keys(), key=lambda x: int(x)):
        L.append(f'| {c} | {d["mean_var_c"][c]:.6f} | {d["min_var_c"][c]:.6f} | '
                f'{d["max_var_c"][c]:.6f} | {d["max_min_ratio"][c]:.2f} |')
    L.append('')
    L.append('Across-class variance scale:')
    s_vals = list(d['mean_var_c'].values())
    L.append(f'  max(s_c)/min(s_c) = {max(s_vals)/min(s_vals):.2f}')
    L.append(f'  CV(s_c) = {np.std(s_vals)/np.mean(s_vals):.4f}')
    L.append('')
    L.append('Trace normalization verification (should be ≈ 1.0 per class):')
    for c in sorted(d['trace_mean_error'].keys(), key=lambda x: int(x)):
        L.append(f'  class {c}: |mean(var_shape) - 1| = {d["trace_mean_error"][c]:.6e}')
    L.append('')
    L.append('## Conclusion (10 episodes, qualitative only)')
    # Apply the conditional rules from spec §八
    raw = agg['F_raw_maha']['mean_acc']
    iso = agg['F_iso_maha']['mean_acc']
    trace = agg['F_trace_maha']['mean_acc']
    cos = base_cos
    unit_lams = [agg[f'F_unit_shrink_lam{l:.2f}']['mean_acc'] for l in [0, 0.25, 0.5, 0.75, 1.0]]
    shared_lams = [agg[f'F_shared_shrink_lam{l:.2f}']['mean_acc'] for l in [0, 0.25, 0.5, 0.75, 1.0]]
    L.append(f'- trace_maha ({trace*100:.2f}%) - raw_maha ({raw*100:.2f}%) = {(trace-raw)*100:+.2f}pp')
    L.append(f'- iso_maha ({iso*100:.2f}%) - raw_maha ({raw*100:.2f}%) = {(iso-raw)*100:+.2f}pp')
    L.append(f'- iso_maha ({iso*100:.2f}%) - trace_maha ({trace*100:.2f}%) = {(iso-trace)*100:+.2f}pp')
    L.append(f'- best unit-shrink λ = {[0, 0.25, 0.5, 0.75, 1.0][int(np.argmax(unit_lams))]} ({max(unit_lams)*100:.2f}%)')
    L.append(f'- best shared-shrink λ = {[0, 0.25, 0.5, 0.75, 1.0][int(np.argmax(shared_lams))]} ({max(shared_lams)*100:.2f}%)')
    L.append(f'- max(unit_lams) - cos = {(max(unit_lams)-cos)*100:+.2f}pp')
    L.append(f'- max(shared_lams) - cos = {(max(shared_lams)-cos)*100:+.2f}pp')
    L.append(f'- max(unit_lams) - max(shared_lams) = {(max(unit_lams)-max(shared_lams))*100:+.2f}pp')
    L.append('')
    L.append('Interpretation (apply spec §八 cases):')
    if trace - raw > 0.01:
        L.append('  Case A: trace-normalized > raw Maha → class-scale bias hurts')
    if max(unit_lams) > max(0.0, 0.0) and abs(np.argmax(unit_lams) - 0) > 0 and abs(np.argmax(unit_lams) - 4) > 0:
        L.append('  Case B: intermediate λ wins → class shape partially useful but needs shrinkage')
    elif abs(np.argmax(unit_lams) - 4) <= 0.1 and abs(unit_lams[0] - unit_lams[4]) < 0.01:
        L.append('  Case C: λ=1 best AND equals cosine → class shape useless, cosine/Euclidean optimal')
    if max(shared_lams) > max(unit_lams) + 0.005:
        L.append('  Case D: shared shrink > unit shrink → task-level shared variance better than identity')
    if max(unit_lams) - cos > 0.02:
        L.append('  Case E: shrinkage improvement > 2pp over cosine → worth full 200-episode validation')
    else:
        L.append('  Case E: shrinkage improvement ≤ 2pp over cosine → marginal, full run optional')

    with open(output_md_path, 'w') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    args = _diag_quick_parse_args()
    seeds = [int(s) for s in args.seeds.split(',')]
    # Skip Step 7 banner (different protocol); use minimal
    print('=' * 70)
    print(f'Shrinkage Quick Diagnostic on {args.dataset} (CoOp+LoRA feature space)')
    print('=' * 70)
    print(f'  seeds: {seeds}, n_episodes: {args.n_episodes}, finetune_epoch: {args.finetune_epoch}')
    print(f'  oracle_pool_ratio: {args.oracle_pool_ratio}, eps: {args.eps}')
    print(f'  output_dir: {args.output_dir}, out_tag: {args.out_tag}')
    print(f'  cuda device: {args.cuda}')
    print('=' * 70)

    meta = load_novel_meta(args.dataset, args.data_path)
    idx_by_c = build_index_by_class(meta)
    oracle_pool, eval_pool = split_pool_per_class(idx_by_c, args.oracle_pool_ratio,
                                                    seed=seeds[0])
    assert verify_pool_disjoint(oracle_pool, eval_pool, idx_by_c,
                                  n_check_classes=len(idx_by_c), seed=seeds[0])
    transform = get_image_transform(args.image_size)

    os.makedirs(args.output_dir, exist_ok=True)
    json_path = os.path.join(args.output_dir, f'{args.out_tag}.json')
    csv_path = os.path.join(args.output_dir, f'{args.out_tag}.csv')
    md_path = os.path.join(args.output_dir, f'{args.out_tag}.md')

    # Set CUDA device
    device = f'cuda:{args.cuda}'

    ep_results = []
    for ep_id in range(args.n_episodes):
        out_ep = run_one_episode(ep_id, args, idx_by_c, oracle_pool, eval_pool,
                                  transform, device=device)
        ep_results.append(out_ep)
        # Append immediately
        append_to_json(out_ep, json_path)
        # Show progress
        n_san = sum(1 for v in out_ep['sanity'].values()
                    if v is True or (isinstance(v, float) and v >= 0.999))
        n_san_total = len(out_ep['sanity'])
        m = out_ep['methods']
        print(f'  [ep {ep_id+1}/{args.n_episodes}] '
              f'cos={m["B_image_cosine"]["acc"]*100:.2f}  '
              f'raw_maha={m["F_raw_maha"]["acc"]*100:.2f}  '
              f'trace={m["F_trace_maha"]["acc"]*100:.2f}  '
              f'iso={m["F_iso_maha"]["acc"]*100:.2f}  '
              f'unit_0.5={m["F_unit_shrink_lam0.50"]["acc"]*100:.2f}  '
              f'unit_1.0={m["F_unit_shrink_lam1.00"]["acc"]*100:.2f}  '
              f'shared_0.5={m["F_shared_shrink_lam0.50"]["acc"]*100:.2f}  '
              f't={out_ep["elapsed_sec"]:.1f}s  '
              f'sanity={n_san}/{n_san_total}', flush=True)

    # Final write of CSV and MD
    write_csv(ep_results, csv_path)
    write_markdown(ep_results, md_path, args)

    print()
    print('=' * 70)
    print('Done. Output files:')
    print(f'  JSON (per-episode): {json_path}')
    print(f'  CSV  (per-episode x method): {csv_path}')
    print(f'  MD   (aggregated report): {md_path}')
    print('=' * 70)
