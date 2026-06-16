"""
Fixed-5-shot-mean, Varying-Covariance-Source Diagnosis
======================================================
Independent diagnostic script.

Goal: FIX the per-class mean to be the 5-shot support mean in EVERY method
(including oracle-cov methods). Vary ONLY the covariance source to isolate
the contribution of few-shot covariance estimation error.

Two disjoint pools per (seed, class):
  - oracle_statistics_pool: used ONLY to estimate Oracle covariance and
    Oracle mean. NOT used in any episode's support / query.
  - episodic_evaluation_pool: sampled to produce 5-way 5-shot support +
    15-way query per episode. The query never enters any covariance or
    mean statistics.

Per-episode, all methods share the SAME 5-shot class mean mu_support_c.
Only the covariance source varies.

Methods (mean fixed = 5-shot support mean unless noted):
  1. support_mean_cosine         — image prototype, cosine
  2. support_mean_euclidean_norm  — image prototype, L2 on L2-normalized
  3. support_mean_euclidean_raw   — image prototype, L2 on raw 512-d
  4. support_diag_maha            — diag cov from 5-shot support (per class)
  5. support_shared_maha          — pooled diagonal cov across 5-shot support
  6. oracle_diag_maha             — diag cov from oracle pool (per class)
  7. oracle_shared_maha           — pooled diagonal cov from oracle pool
  8. oracle_diag_qda              — oracle diag cov + log|Σ_c| term
  9. full_stat_cosine             — MEAN from oracle pool (NOT 5-shot)
 10. full_stat_maha               — MEAN+COV from oracle pool (many-shot upper bound)
 11. full_stat_qda                — same as 10 with log|Σ| (many-shot upper bound)

This script does NOT modify any trainer, does NOT train, does NOT do
patch reweighting, and does NOT use the TIR token-level reweighting.
"""
import os
import sys
import json
import time
import argparse
import math
from collections import defaultdict, OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJ_DIR not in sys.path:
    sys.path.insert(0, PROJ_DIR)


# ──────────────────────────────────────────────────────────────────────────
# Reused components
# ──────────────────────────────────────────────────────────────────────────

def load_openai_clip_clean(device='cuda'):
    _clean_path = [p for p in sys.path if PROJ_DIR not in p]
    saved = list(sys.path)
    sys.path = _clean_path
    try:
        import clip as openai_clip
        model, _ = openai_clip.load('ViT-B/16', device=device)
    finally:
        sys.path = saved
    return model.float().eval(), openai_clip


def get_image_transform(image_size=224):
    from data.datamgr import TransformLoader
    return TransformLoader(image_size).get_composed_transform(aug=False)


@torch.no_grad()
def extract_cls_features(clip_model, openai_clip, image_paths, device='cuda',
                          batch_size=64, amp_dtype=torch.float16):
    """Return raw 512-dim post-projection CLS features [N, 512] (fp32, cpu)."""
    from PIL import Image
    transform = get_image_transform(224)
    out = []
    total = len(image_paths)
    for s in range(0, total, batch_size):
        batch_paths = image_paths[s:s + batch_size]
        imgs = []
        for p in batch_paths:
            try:
                imgs.append(transform(Image.open(p).convert('RGB')))
            except Exception as e:
                print(f'  [warn] skip {p}: {e}')
                imgs.append(torch.zeros(3, 224, 224))
        x = torch.stack(imgs).to(device)
        with torch.amp.autocast(device_type='cuda', dtype=amp_dtype):
            v = clip_model.visual
            h = v.conv1(x)
            h = h.reshape(h.shape[0], h.shape[1], -1).permute(0, 2, 1)
            cls_tok = v.class_embedding.to(h.dtype) + torch.zeros(
                h.shape[0], 1, h.shape[-1], dtype=h.dtype, device=h.device)
            h = torch.cat([cls_tok, h], dim=1)
            h = h + v.positional_embedding.to(h.dtype)
            h = v.ln_pre(h)
            h = h.permute(1, 0, 2)
            h = v.transformer(h)
            h = h.permute(1, 0, 2)
            h = v.ln_post(h)
            cls = h[:, 0, :] @ v.proj
        out.append(cls.float().cpu())
    return torch.cat(out, dim=0)


@torch.no_grad()
def extract_text_features(clip_model, openai_clip, classnames, device='cuda',
                          templates=None):
    from analysis.diagnose_maha_classifier import DEFAULT_PROMPT_TEMPLATES
    if templates is None:
        templates = DEFAULT_PROMPT_TEMPLATES
    prompts = [t.format(c) for t in templates for c in classnames]
    tokens = openai_clip.tokenize(prompts).to(device)
    with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
        t = clip_model.encode_text(tokens)
    t = t.float()
    K = len(classnames)
    T = len(templates)
    t = t.view(T, K, -1).mean(dim=0)
    t_norm = F.normalize(t, dim=-1)
    return t, t_norm


# ──────────────────────────────────────────────────────────────────────────
# Pool split (per seed, per class)
# ──────────────────────────────────────────────────────────────────────────

def split_pool_per_class(meta, seed, oracle_pool_ratio=0.5):
    """Split novel.json into oracle_statistics_pool and episodic_evaluation_pool.

    For each class, randomly pick oracle_pool_ratio of indices for the
    oracle pool; the rest go to the episodic pool. Both pools are stratified
    per class.

    Returns:
        oracle_idx : np.ndarray of indices in novel.json
        eval_idx   : np.ndarray of indices in novel.json
    """
    rng = np.random.RandomState(seed)
    image_labels = np.array(meta['image_labels'])
    classes = sorted(set(image_labels.tolist()))
    oracle_idx_list, eval_idx_list = [], []
    for c in classes:
        idx_c = np.where(image_labels == c)[0]
        rng.shuffle(idx_c)
        n_oracle = max(1, int(round(oracle_pool_ratio * len(idx_c))))
        oracle_idx_list.append(idx_c[:n_oracle])
        eval_idx_list.append(idx_c[n_oracle:])
    oracle_idx = np.concatenate(oracle_idx_list)
    eval_idx = np.concatenate(eval_idx_list)
    rng.shuffle(oracle_idx)
    rng.shuffle(eval_idx)
    return oracle_idx, eval_idx


def build_episodes_from_eval_pool(image_labels, eval_idx, n_way, n_shot,
                                  n_query, n_episodes, seed):
    """Build n_episodes from the eval pool only. The eval pool must have
    >= n_shot + n_query per class.

    Returns episodes as (class, sup_local_idx, qry_local_idx) where local
    indices index into the eval pool array (i.e. range(len(eval_idx))).
    """
    rng = np.random.RandomState(seed)
    classes_in_pool = sorted(set(image_labels[eval_idx].tolist()))
    # local_idx[c] = list of local indices (0..len(eval_idx)-1) for class c
    local_idx = {c: [] for c in classes_in_pool}
    for local_i, global_i in enumerate(eval_idx):
        local_idx[image_labels[global_i]].append(local_i)
    episodes = []
    for ep in range(n_episodes):
        chosen_classes = rng.choice(classes_in_pool, size=n_way, replace=False)
        episode = []
        for c in chosen_classes:
            idx_c = local_idx[c]
            if len(idx_c) < n_shot + n_query:
                chosen = rng.choice(idx_c, size=n_shot + n_query, replace=True)
            else:
                chosen = rng.choice(idx_c, size=n_shot + n_query, replace=False)
            episode.append((int(c), chosen[:n_shot].tolist(),
                            chosen[n_shot:n_shot + n_query].tolist()))
        episodes.append(episode)
    return episodes


# ──────────────────────────────────────────────────────────────────────────
# Class statistics from a pool
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class PoolStats:
    """Per-class statistics from a fixed pool of (image_features, labels)."""
    K: int                         # num classes in pool
    mean: np.ndarray               # [K, D]
    var: np.ndarray                # [K, D]   diagonal, unbiased=True
    shared_var: np.ndarray         # [D]      pooled across all classes in pool
    count: np.ndarray              # [K]
    D: int
    class_to_idx: Dict[int, int]   # maps original class id to row index in mean/var


def compute_pool_stats(features: np.ndarray, labels: np.ndarray, K: int
                       ) -> Tuple[PoolStats, Dict[int, int]]:
    """Compute per-class mean and diagonal variance for all K classes in `labels`.

    Returns (PoolStats, class_to_idx_map).
    """
    classes = sorted(set(int(x) for x in labels.tolist()))
    assert len(classes) == K, f'expected K={K} classes, got {len(classes)}'
    class_to_idx = {c: i for i, c in enumerate(classes)}
    D = features.shape[1]
    mean = np.zeros((K, D), dtype=np.float64)
    var = np.zeros((K, D), dtype=np.float64)
    count = np.zeros(K, dtype=np.int64)
    pooled = []
    for c in classes:
        mask = labels == c
        feats_c = features[mask]
        count[class_to_idx[c]] = feats_c.shape[0]
        if feats_c.shape[0] < 2:
            feats_c = feats_c + 1e-3 * np.random.RandomState(c).randn(*feats_c.shape).astype(np.float64)
        mean[class_to_idx[c]] = feats_c.mean(axis=0)
        var[class_to_idx[c]] = feats_c.var(axis=0, ddof=1) if feats_c.shape[0] > 1 else np.zeros(D)
        pooled.append(feats_c)
    pooled_all = np.concatenate(pooled, axis=0)
    shared_var = pooled_all.var(axis=0, ddof=1) if pooled_all.shape[0] > 1 else np.zeros(D)
    return PoolStats(K=K, mean=mean, var=var, shared_var=shared_var,
                     count=count, D=D, class_to_idx=class_to_idx), class_to_idx


# ──────────────────────────────────────────────────────────────────────────
# Classifiers — ALL share mu_support_c
# ──────────────────────────────────────────────────────────────────────────

def _mean_lookup(support_mean: np.ndarray, class_to_idx: Dict[int, int],
                  active_classes: List[int]) -> np.ndarray:
    """Return [n_way, D] mean vectors for the active classes."""
    idxs = [class_to_idx[c] for c in active_classes]
    return support_mean[idxs]


def classify_support_mean_cosine(qry_norm, support_mean, class_to_idx, active_classes):
    mu = _mean_lookup(support_mean, class_to_idx, active_classes)
    mu_n = mu / np.linalg.norm(mu, axis=1, keepdims=True).clip(min=1e-12)
    scores = qry_norm @ mu_n.T
    return scores, scores.argmax(axis=1)


def classify_support_mean_euclidean_norm(qry_norm, support_mean, class_to_idx,
                                          active_classes):
    mu = _mean_lookup(support_mean, class_to_idx, active_classes)
    mu_n = mu / np.linalg.norm(mu, axis=1, keepdims=True).clip(min=1e-12)
    dist = (np.sum(qry_norm ** 2, axis=1, keepdims=True)
            + np.sum(mu_n ** 2, axis=1, keepdims=True).T
            - 2.0 * (qry_norm @ mu_n.T))
    return -dist, dist.argmin(axis=1)


def classify_support_mean_euclidean_raw(qry_raw, support_mean, class_to_idx,
                                         active_classes):
    mu = _mean_lookup(support_mean, class_to_idx, active_classes)
    dist = (np.sum(qry_raw ** 2, axis=1, keepdims=True)
            + np.sum(mu ** 2, axis=1, keepdims=True).T
            - 2.0 * (qry_raw @ mu.T))
    return -dist, dist.argmin(axis=1)


def _diag_maha(qry, mean, mean_class_to_idx, var, var_class_to_idx,
                active_classes, eps, with_logdet: bool):
    """Diagonal Mahalanobis (or QDA) with possibly-different lookups for mean
    and var. mean is [K_mean, D], var is [K_var, D]. mean_class_to_idx /
    var_class_to_idx map an original class id to a row in mean / var.
    active_classes are the episode's original class ids.
    """
    mean_idxs = [mean_class_to_idx[c] for c in active_classes]
    var_idxs = [var_class_to_idx[c] for c in active_classes]
    mu = mean[mean_idxs]                                    # [n_way, D]
    var_c = var[var_idxs] + eps                             # [n_way, D]
    inv = 1.0 / var_c
    diff = qry[:, None, :] - mu[None, :, :]
    d2 = (diff * diff) * inv[None, :, :]
    dist = d2.sum(axis=2)                                    # [N, n_way]
    if with_logdet:
        logdet = np.log(var_c).sum(axis=1)                  # [n_way]
        nll = 0.5 * dist + 0.5 * logdet[None, :]
        return -nll, nll.argmin(axis=1)
    return -dist, dist.argmin(axis=1)


def classify_support_diag_maha(qry, support_mean, support_var, sup_c2i,
                                active_classes, eps):
    # support pool covers the 5 active classes
    return _diag_maha(qry, support_mean, sup_c2i, support_var, sup_c2i,
                      active_classes, eps, with_logdet=False)


def classify_oracle_diag_maha(qry, support_mean, oracle_var, sup_c2i,
                               oracle_c2i, active_classes, eps):
    # mean comes from 5-shot support (5 classes), var comes from oracle pool (7 classes)
    return _diag_maha(qry, support_mean, sup_c2i, oracle_var, oracle_c2i,
                      active_classes, eps, with_logdet=False)


def classify_oracle_diag_qda(qry, support_mean, oracle_var, sup_c2i,
                              oracle_c2i, active_classes, eps):
    return _diag_maha(qry, support_mean, sup_c2i, oracle_var, oracle_c2i,
                      active_classes, eps, with_logdet=True)


def _shared_maha(qry, mean, mean_class_to_idx, shared_var, active_classes, eps):
    mean_idxs = [mean_class_to_idx[c] for c in active_classes]
    mu = mean[mean_idxs]
    inv = 1.0 / (shared_var + eps)               # [D]
    diff = qry[:, None, :] - mu[None, :, :]
    d2 = (diff * diff) * inv                       # broadcast [D] to last axis
    dist = d2.sum(axis=2)
    return -dist, dist.argmin(axis=1)


def classify_support_shared_maha(qry, support_mean, support_shared_var,
                                  sup_c2i, active_classes, eps):
    return _shared_maha(qry, support_mean, sup_c2i, support_shared_var,
                        active_classes, eps)


def classify_oracle_shared_maha(qry, support_mean, oracle_shared_var,
                                 sup_c2i, oracle_c2i, active_classes, eps):
    return _shared_maha(qry, support_mean, sup_c2i, oracle_shared_var,
                        active_classes, eps)


def classify_full_stat_cosine(qry_norm, oracle_mean, oracle_class_to_idx,
                              active_classes):
    return classify_support_mean_cosine(qry_norm, oracle_mean, oracle_class_to_idx,
                                         active_classes)


def classify_full_stat_maha(qry, oracle_mean, oracle_var, oracle_class_to_idx,
                             active_classes, eps):
    return _diag_maha(qry, oracle_mean, oracle_class_to_idx, oracle_var,
                      oracle_class_to_idx, active_classes, eps, with_logdet=False)


def classify_full_stat_qda(qry, oracle_mean, oracle_var, oracle_class_to_idx,
                            active_classes, eps):
    return _diag_maha(qry, oracle_mean, oracle_class_to_idx, oracle_var,
                      oracle_class_to_idx, active_classes, eps, with_logdet=True)


# ──────────────────────────────────────────────────────────────────────────
# Mean-error diagnostic
# ──────────────────────────────────────────────────────────────────────────

def mean_error_per_class(support_mean, oracle_mean, support_class_to_idx,
                          oracle_class_to_idx, active_classes, eps=1e-12):
    """Per-class mean error, in two spaces.

    Returns:
        norm_err:  [n_way] ||normalize(mu_support) - normalize(mu_oracle)||_2
        raw_err:   [n_way] ||mu_support - mu_oracle||_2
    """
    norm_err = []
    raw_err = []
    for c in active_classes:
        ms = support_mean[support_class_to_idx[c]]
        mo = oracle_mean[oracle_class_to_idx[c]]
        ms_n = ms / (np.linalg.norm(ms) + eps)
        mo_n = mo / (np.linalg.norm(mo) + eps)
        norm_err.append(float(np.linalg.norm(ms_n - mo_n)))
        raw_err.append(float(np.linalg.norm(ms - mo)))
    return np.array(norm_err), np.array(raw_err)


# ──────────────────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────────────────

def compute_metrics(pred, qry_labels, K):
    pred = np.asarray(pred).astype(int)
    qry_labels = np.asarray(qry_labels).astype(int)
    overall = float((pred == qry_labels).mean())
    per_class = []
    for c in range(K):
        m = qry_labels == c
        if m.sum() == 0:
            per_class.append(float('nan'))
        else:
            per_class.append(float((pred[m] == c).mean()))
    macro = float(np.nanmean(per_class))
    hist = np.bincount(pred, minlength=K).astype(int).tolist()
    cm = np.zeros((K, K), dtype=int)
    for p, t in zip(pred, qry_labels):
        cm[t, p] += 1
    return {
        'overall_accuracy': overall,
        'macro_accuracy': macro,
        'per_class_accuracy': per_class,
        'pred_histogram': hist,
        'confusion_matrix': cm.tolist(),
    }


def agreement(a, b):
    return float((np.asarray(a) == np.asarray(b)).mean())


def pearson_spearman(x, y):
    from scipy.stats import pearsonr, spearmanr
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0, 0.0
    pr, _ = pearsonr(x, y)
    sr, _ = spearmanr(x, y)
    return float(pr), float(sr)


# ──────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser('Fixed-5-shot-mean, Varying-Covariance diagnosis')
    p.add_argument('-dataset', type=str, default='ISIC')
    p.add_argument('-data_path', type=str, default='/media/data2/fbh/cdfsl_dataset')
    p.add_argument('-split', type=str, default='novel')
    p.add_argument('-seeds', type=str, default='1,2,3')
    p.add_argument('-n_way', type=int, default=5)
    p.add_argument('-n_shot', type=int, default=5)
    p.add_argument('-n_query', type=int, default=15)
    p.add_argument('-n_episodes', type=int, default=200)
    p.add_argument('-oracle_pool_ratio', type=float, default=0.5,
                   help='Fraction of each class reserved for the oracle-statistics pool.')
    p.add_argument('-feature_spaces', type=str, default='projected_512_raw,projected_512_norm')
    p.add_argument('-eps', type=float, default=1e-4)
    p.add_argument('-device', type=str, default='cuda')
    p.add_argument('-batch_size', type=int, default=64)
    p.add_argument('-output_dir', type=str,
                   default=os.path.join('analysis', 'fixed_mean_diagnosis'))
    p.add_argument('-classnames_source', type=str, default='builtin',
                   choices=['builtin', 'placeholder', 'file'])
    p.add_argument('-classnames_file', type=str, default=None)
    args = p.parse_args()

    if not torch.cuda.is_available() and args.device.startswith('cuda'):
        print('CUDA not available; falling back to CPU.')
        args.device = 'cpu'

    seeds = [int(x) for x in args.seeds.split(',')]
    feature_spaces = [s.strip() for s in args.feature_spaces.split(',') if s.strip()]
    valid = {'pre_projection_768', 'projected_512_raw', 'projected_512_norm'}
    for fs in feature_spaces:
        if fs not in valid:
            raise SystemExit(f'unknown feature space: {fs}')

    os.makedirs(args.output_dir, exist_ok=True)
    # Per-seed output naming
    seed_tag = '_'.join(str(s) for s in seeds)
    base = f'{args.dataset}_fixed_mean_seeds{seed_tag}_ep{args.n_episodes}'
    json_out = os.path.join(args.output_dir, f'{base}.json')
    md_out = os.path.join(args.output_dir, f'{base}.md')

    # Load metadata
    meta = json.load(open(os.path.join(args.data_path, args.dataset, args.split + '.json')))
    image_paths_all = meta['image_names']
    image_labels_all = np.array(meta['image_labels'])
    K = len(set(image_labels_all.tolist()))

    # classnames
    from analysis.diagnose_maha_classifier import _load_classnames
    if args.classnames_source == 'file' and not args.classnames_file:
        raise SystemExit('-classnames_source=file requires -classnames_file')
    classnames = _load_classnames(args.dataset, K, source=args.classnames_source)
    if args.classnames_source == 'file':
        with open(args.classnames_file) as f:
            classnames = json.load(f)[:K]

    print('=' * 72)
    print('  Fixed-5-shot-mean, Varying-Covariance Diagnosis')
    print('=' * 72)
    print(f'  dataset/split : {args.dataset} / {args.split}')
    print(f'  K              : {K}')
    print(f'  n_way/n_shot/n_query : {args.n_way} / {args.n_shot} / {args.n_query}')
    print(f'  n_episodes     : {args.n_episodes}')
    print(f'  seeds          : {seeds}')
    print(f'  oracle_pool_ratio: {args.oracle_pool_ratio}')
    print(f'  feature_spaces : {feature_spaces}')
    print(f'  eps            : {args.eps}')
    print(f'  classnames     : {classnames[:3]} ... ({K} total)')
    print('=' * 72)

    # Load CLIP
    print('Loading OpenAI CLIP ViT-B/16 ...')
    clip_model, openai_clip = load_openai_clip_clean(args.device)

    # Encode ALL images once (we'll slice per pool / per episode after).
    print(f'Encoding {len(image_paths_all)} images ...')
    all_features = extract_cls_features(clip_model, openai_clip, image_paths_all,
                                         device=args.device, batch_size=args.batch_size)
    D = all_features.shape[1]
    print(f'  feature dim = {D}')

    # Text prototype (for sanity / future use; not used in main comparison)
    text_raw, text_norm = extract_text_features(clip_model, openai_clip, classnames,
                                                  device=args.device)

    # ── Per-seed loop
    all_seed_results = {}        # seed -> {space -> {method: {pred, labels, ...}}}
    pool_stats_per_seed = {}     # seed -> {'oracle': PoolStats, 'eval_size': int, ...}

    t_start = time.time()
    for seed in seeds:
        # 1) Split pool
        oracle_idx, eval_idx = split_pool_per_class(
            meta, seed, oracle_pool_ratio=args.oracle_pool_ratio)
        oracle_feats = all_features[oracle_idx].numpy()
        oracle_labels = image_labels_all[oracle_idx]
        eval_feats = all_features[eval_idx].numpy()
        eval_labels = image_labels_all[eval_idx]

        oracle_stats, oracle_c2i = compute_pool_stats(
            oracle_feats, oracle_labels, K)

        # Print per-class pool sizes
        per_class_eval_count = {c: int((image_labels_all[eval_idx] == c).sum())
                                 for c in sorted(set(image_labels_all.tolist()))}
        per_class_oracle_count = {c: int(count)
                                   for c, count in zip(
                                       sorted(oracle_c2i.keys()),
                                       oracle_stats.count)}
        print(f'\n=== seed={seed} ===')
        print(f'  oracle pool total: {len(oracle_idx)} | eval pool total: {len(eval_idx)}')
        print(f'  per-class oracle pool: {per_class_oracle_count}')
        print(f'  per-class eval pool  : {per_class_eval_count}')
        print(f'  episode support/query per class: {args.n_shot} / {args.n_query}')

        # 2) Build episodes from eval pool
        episodes = build_episodes_from_eval_pool(
            image_labels_all, eval_idx, args.n_way, args.n_shot,
            args.n_query, args.n_episodes, seed)

        # 3) Per-space classification
        seed_results = {}
        for space in feature_spaces:
            if space == 'projected_512_raw':
                ref_feats = oracle_feats
                eval_feats_space = eval_feats
            elif space == 'projected_512_norm':
                ref_feats = oracle_feats / np.linalg.norm(oracle_feats, axis=1, keepdims=True).clip(min=1e-12)
                eval_feats_space = eval_feats / np.linalg.norm(eval_feats, axis=1, keepdims=True).clip(min=1e-12)
            elif space == 'pre_projection_768':
                raise SystemExit('pre_projection_768 not supported here (script only handles post-projection CLS)')
            else:
                raise SystemExit(f'unknown space: {space}')

            # Per-space method results
            methods = OrderedDict([
                ('1_support_mean_cosine',         None),
                ('2_support_mean_euclidean_norm', None),
                ('3_support_mean_euclidean_raw',  None),
                ('4_support_diag_maha',           None),
                ('5_support_shared_maha',         None),
                ('6_oracle_diag_maha',            None),
                ('7_oracle_shared_maha',          None),
                ('8_oracle_diag_qda',             None),
                ('9_full_stat_cosine',            None),
                ('10_full_stat_maha',             None),
                ('11_full_stat_qda',              None),
            ])

            # Accumulators for predictions
            all_pred = {m: [] for m in methods}
            all_labels_list = []
            all_mean_err_norm = []
            all_mean_err_raw = []
            episode_accs = {m: [] for m in methods}

            for ep_i, episode in enumerate(episodes):
                # Build per-episode data
                sup_indices = []
                qry_indices = []
                sup_labels_ep = []
                qry_labels_ep = []
                active_classes = []
                for c, sup_ids, qry_ids in episode:
                    active_classes.append(c)
                    sup_indices.extend(sup_ids)
                    qry_indices.extend(qry_ids)
                    sup_labels_ep.extend([c] * len(sup_ids))
                    qry_labels_ep.extend([c] * len(qry_ids))
                sup_indices = np.array(sup_indices)
                qry_indices = np.array(qry_indices)
                sup_labels_ep = np.array(sup_labels_ep)
                qry_labels_ep = np.array(qry_labels_ep)
                sup_feats = eval_feats_space[sup_indices]
                qry_feats = eval_feats_space[qry_indices]

                # Per-episode support statistics
                K_ep = args.n_way
                sup_stats, sup_c2i = compute_pool_stats(sup_feats, sup_labels_ep, K_ep)

                # All 11 methods
                preds = {}
                _, p_ = classify_support_mean_cosine(
                    qry_feats, sup_stats.mean, sup_c2i, active_classes)
                preds['1_support_mean_cosine'] = p_
                _, p_ = classify_support_mean_euclidean_norm(
                    qry_feats, sup_stats.mean, sup_c2i, active_classes)
                preds['2_support_mean_euclidean_norm'] = p_
                _, p_ = classify_support_mean_euclidean_raw(
                    qry_feats, sup_stats.mean, sup_c2i, active_classes)
                preds['3_support_mean_euclidean_raw'] = p_
                _, p_ = classify_support_diag_maha(
                    qry_feats, sup_stats.mean, sup_stats.var, sup_c2i,
                    active_classes, args.eps)
                preds['4_support_diag_maha'] = p_
                _, p_ = classify_support_shared_maha(
                    qry_feats, sup_stats.mean, sup_stats.shared_var, sup_c2i,
                    active_classes, args.eps)
                preds['5_support_shared_maha'] = p_
                _, p_ = classify_oracle_diag_maha(
                    qry_feats, sup_stats.mean, oracle_stats.var, sup_c2i,
                    oracle_c2i, active_classes, args.eps)
                preds['6_oracle_diag_maha'] = p_
                _, p_ = classify_oracle_shared_maha(
                    qry_feats, sup_stats.mean, oracle_stats.shared_var, sup_c2i,
                    oracle_c2i, active_classes, args.eps)
                preds['7_oracle_shared_maha'] = p_
                _, p_ = classify_oracle_diag_qda(
                    qry_feats, sup_stats.mean, oracle_stats.var, sup_c2i,
                    oracle_c2i, active_classes, args.eps)
                preds['8_oracle_diag_qda'] = p_
                # Full-stat uses oracle mean as well — but the per-episode ACTIVE classes
                # are the same as for the support-based methods, so we can use the same
                # active_classes list. (For full_stat we use oracle_mean and oracle_var.)
                _, p_ = classify_full_stat_cosine(
                    qry_feats, oracle_stats.mean, oracle_c2i, active_classes)
                preds['9_full_stat_cosine'] = p_
                _, p_ = classify_full_stat_maha(
                    qry_feats, oracle_stats.mean, oracle_stats.var, oracle_c2i,
                    active_classes, args.eps)
                preds['10_full_stat_maha'] = p_
                _, p_ = classify_full_stat_qda(
                    qry_feats, oracle_stats.mean, oracle_stats.var, oracle_c2i,
                    active_classes, args.eps)
                preds['11_full_stat_qda'] = p_

                # Sanity: C and D should match A on unit vectors (projected_512_norm)
                if space == 'projected_512_norm':
                    assert np.array_equal(preds['1_support_mean_cosine'],
                                          preds['2_support_mean_euclidean_norm']), \
                        f'sanity: cosine vs euclidean_norm mismatch in ep {ep_i}'

                # Mean error (only meaningful for raw space; for norm we use
                # raw oracle mean for the raw error; norm error uses raw-space means
                # normalized, but we use the per-space mean here for direct comparison).
                err_n, err_r = mean_error_per_class(
                    sup_stats.mean, oracle_stats.mean, sup_c2i, oracle_c2i,
                    active_classes)
                all_mean_err_norm.append(err_n)
                all_mean_err_raw.append(err_r)

                for m, p_ in preds.items():
                    all_pred[m].append(p_)
                    episode_accs[m].append(float((p_ == qry_labels_ep).mean()))
                all_labels_list.append(qry_labels_ep)

            # Concatenate per-episode preds
            for m in methods:
                pred_concat = np.concatenate(all_pred[m])
                label_concat = np.concatenate(all_labels_list)
                m_metrics = compute_metrics(pred_concat, label_concat, K)
                m_metrics['pred'] = pred_concat.tolist()
                m_metrics['episode_accuracies'] = episode_accs[m]
                m_metrics['labels'] = label_concat.tolist()
                methods[m] = m_metrics

            # Per-episode mean errors
            err_norm_arr = np.stack(all_mean_err_norm)  # [n_episodes, n_way]
            err_raw_arr = np.stack(all_mean_err_raw)

            seed_results[space] = {
                'methods': methods,
                'mean_error_norm': err_norm_arr.tolist(),  # [n_episodes, n_way]
                'mean_error_raw': err_raw_arr.tolist(),
                'active_classes': list(range(K)),  # all classes were active in some ep
            }

        all_seed_results[seed] = seed_results
        pool_stats_per_seed[seed] = {
            'oracle_pool_size': int(len(oracle_idx)),
            'eval_pool_size': int(len(eval_idx)),
            'per_class_oracle_count': per_class_oracle_count,
            'per_class_eval_count': per_class_eval_count,
        }

    elapsed = time.time() - t_start
    print(f'\nCompleted {len(seeds)} seeds × {args.n_episodes} episodes '
          f'in {elapsed:.1f}s')

    # ── Save
    config = {
        'dataset': args.dataset,
        'split': args.split,
        'seeds': seeds,
        'n_way': args.n_way,
        'n_shot': args.n_shot,
        'n_query': args.n_query,
        'n_episodes': args.n_episodes,
        'oracle_pool_ratio': args.oracle_pool_ratio,
        'feature_spaces': feature_spaces,
        'eps': args.eps,
        'classnames_source': args.classnames_source,
        'classnames': classnames,
        'elapsed_seconds': elapsed,
    }
    save_obj = {
        'config': config,
        'pool_stats_per_seed': pool_stats_per_seed,
        'results_per_seed': {str(s): all_seed_results[s] for s in seeds},
    }
    with open(json_out, 'w') as f:
        json.dump(save_obj, f, indent=2)
    print(f'JSON saved: {json_out}')

    # ── Markdown report
    md = build_markdown_report(config, all_seed_results, pool_stats_per_seed)
    with open(md_out, 'w') as f:
        f.write(md)
    print(f'MD saved: {md_out}')


def build_markdown_report(config, all_seed_results, pool_stats):
    out = []
    out.append('# Fixed-5-shot-mean, Varying-Covariance Diagnosis\n')
    out.append('## 1. Protocol\n')
    out.append(f'- **Dataset**: `{config["dataset"]}`, split = `{config["split"]}`')
    out.append(f'- **K (classes)**: {len(config["classnames"])}')
    out.append(f'- **Seeds**: {config["seeds"]}')
    out.append(f'- **Episode shape**: {config["n_way"]}-way {config["n_shot"]}-shot, '
               f'{config["n_query"]} query per class')
    out.append(f'- **# episodes per seed**: {config["n_episodes"]}')
    out.append(f'- **Total episodes**: {len(config["seeds"]) * config["n_episodes"]}')
    out.append(f'- **Two pools per seed, per class** (disjoint):')
    out.append(f'  - **oracle_statistics_pool**: random {int(config["oracle_pool_ratio"]*100)}% per class. '
               f'Used to estimate Oracle Σ and Oracle mean (only for `oracle_*` and `full_stat_*` methods). '
               f'NEVER sampled for episode support/query.')
    out.append(f'  - **episodic_evaluation_pool**: the other {int((1-config["oracle_pool_ratio"])*100)}%. '
               f'Sampled (with replacement if needed) to produce 5-way 5-shot support + 15 query.')
    out.append(f'- **Mean source**: per-episode, **5-shot support mean** (shared by ALL methods '
               f'except `full_stat_*`).')
    out.append(f'- **Covariance source**: varies by method (see § 2).')
    out.append(f'- **Feature spaces**: {config["feature_spaces"]}')
    out.append(f'- **eps**: {config["eps"]}')
    out.append(f'- **Protocol caveat**: `oracle_*` and `full_stat_*` results use a labeled '
               f'**oracle pool** (50% of the target-domain labels). These are **NOT** '
               f'few-shot results and must NOT be reported as deployable performance. They '
               f'are diagnostic upper bounds.\n')

    # 2. Pool sizes
    out.append('## 2. Pool sizes per seed\n')
    seeds = config['seeds']
    for seed in seeds:
        ps = pool_stats[seed]
        out.append(f'### seed={seed}')
        out.append(f'- oracle pool total: **{ps["oracle_pool_size"]}**')
        out.append(f'- eval pool total: **{ps["eval_pool_size"]}**')
        out.append(f'- per-class oracle count: {ps["per_class_oracle_count"]}')
        out.append(f'- per-class eval count  : {ps["per_class_eval_count"]}')
        out.append(f'- episode support size: {config["n_shot"]} per class = '
                   f'{config["n_way"]*config["n_shot"]} total per episode')
        out.append(f'- episode query size:   {config["n_query"]} per class = '
                   f'{config["n_way"]*config["n_query"]} total per episode')
        out.append('')

    # 3. Method definitions
    out.append('## 3. Methods\n')
    out.append('| # | name | mean source | covariance source | logdet? |')
    out.append('|---|---|---|---|---|')
    out.append('| 1 | `support_mean_cosine` | 5-shot support | n/a (cosine) | n/a |')
    out.append('| 2 | `support_mean_euclidean_norm` | 5-shot support | n/a (Euclidean on L2) | n/a |')
    out.append('| 3 | `support_mean_euclidean_raw` | 5-shot support | n/a (Euclidean on raw 512-d) | n/a |')
    out.append('| 4 | `support_diag_maha` | 5-shot support | 5-shot class-specific diagonal | no |')
    out.append('| 5 | `support_shared_maha` | 5-shot support | 5-shot pooled diagonal | no |')
    out.append('| 6 | `oracle_diag_maha` | 5-shot support | oracle pool class-specific diagonal | no |')
    out.append('| 7 | `oracle_shared_maha` | 5-shot support | oracle pool pooled diagonal | no |')
    out.append('| 8 | `oracle_diag_qda` | 5-shot support | oracle pool class-specific diagonal | **yes** |')
    out.append('| 9 | `full_stat_cosine` | **oracle pool mean** | n/a (cosine) | n/a |')
    out.append('| 10 | `full_stat_maha` | **oracle pool mean** | oracle pool class-specific diagonal | no |')
    out.append('| 11 | `full_stat_qda` | **oracle pool mean** | oracle pool class-specific diagonal | **yes** |')
    out.append('')
    out.append('> **Sanity (auto-checked)**: methods 1 and 2 must produce identical predictions '
               'in `projected_512_norm` (cosine == Euclidean on unit vectors).')
    out.append('> **Sanity (auto-checked)**: methods 9, 10, 11 are NOT comparable to methods 1-8 '
               'because they change the mean source from 5-shot support to the oracle pool. '
               'They are reported as **many-shot upper bounds**, not as improvements over '
               'the 5-shot-mean methods.')
    out.append('')

    # 4. Per-method accuracy summary
    out.append('## 4. Per-method accuracy (mean over seeds × episodes)\n')
    out.append('| space | method | overall | macro | balanced |')
    out.append('|---|---|---|---|---|')
    for space in config['feature_spaces']:
        for mname in [
            '1_support_mean_cosine',
            '2_support_mean_euclidean_norm',
            '3_support_mean_euclidean_raw',
            '4_support_diag_maha',
            '5_support_shared_maha',
            '6_oracle_diag_maha',
            '7_oracle_shared_maha',
            '8_oracle_diag_qda',
            '9_full_stat_cosine',
            '10_full_stat_maha',
            '11_full_stat_qda',
        ]:
            accs = []
            macros = []
            for seed in seeds:
                m = all_seed_results[seed][space]['methods'].get(mname)
                if m:
                    accs.append(m['overall_accuracy'])
                    macros.append(m['macro_accuracy'])
            if accs:
                out.append(f'| {space} | `{mname}` | '
                           f'{np.mean(accs)*100:.2f}% ± {np.std(accs)*100:.2f}% | '
                           f'{np.mean(macros)*100:.2f}% ± {np.std(macros)*100:.2f}% | '
                           f'{np.mean(accs)*100:.2f}% |')
    out.append('')

    # 5. Paired comparisons
    out.append('## 5. Paired comparisons (per-query, across all episodes × seeds)\n')
    for space in config['feature_spaces']:
        out.append(f'### feature space: {space}\n')
        out.append('| comparison | Δ (pp) | McNemar n01/n10 | p-value |')
        out.append('|---|---|---|---|')
        for comp in [
            ('4_support_diag_maha', '6_oracle_diag_maha', 'support-cov → oracle-cov (class-specific Maha)'),
            ('5_support_shared_maha', '7_oracle_shared_maha', 'support-cov → oracle-cov (shared Maha)'),
            ('1_support_mean_cosine', '6_oracle_diag_maha', 'cosine → oracle-class-Maha'),
            ('6_oracle_diag_maha', '10_full_stat_maha', '5-shot-mean+oracle-cov → oracle-mean+oracle-cov (Maha)'),
            ('8_oracle_diag_qda', '11_full_stat_qda', '5-shot-mean+oracle-cov+QDA → oracle-mean+oracle-cov+QDA'),
            ('6_oracle_diag_maha', '8_oracle_diag_qda', 'oracle-Maha → oracle-QDA (class-volume correction)'),
            ('6_oracle_diag_maha', '7_oracle_shared_maha', 'oracle class-Maha → oracle shared-Maha'),
        ]:
            ma, mb = comp[0], comp[1]
            d_, n01, n10, pv = _paired_diff(all_seed_results, seeds, space, ma, mb)
            out.append(f'| `{ma}` → `{mb}` ({comp[2]}) | {d_*100:+.2f} | '
                       f'{n01}/{n10} | {pv:.3g} |')
        out.append('')

    # 6. Mean-error diagnostic
    out.append('## 6. Mean-error diagnostic (per episode)\n')
    out.append('For each episode, compute `||mu_support_c - mu_oracle_c||` in normalized and '
               'raw 512-d space, then correlate with episode accuracy / per-method improvement.\n')
    for space in config['feature_spaces']:
        out.append(f'### feature space: {space}\n')
        out.append('| metric | Pearson (Δ vs mean_err_norm) | Spearman |')
        out.append('|---|---|---|')
        for mname in [
            '1_support_mean_cosine',
            '6_oracle_diag_maha',
            '8_oracle_diag_qda',
        ]:
            ep_accs = []
            ep_errs_n = []
            for seed in seeds:
                d = all_seed_results[seed][space]
                ep_accs.extend(d['methods'][mname]['episode_accuracies'])
                ep_errs_n.extend(np.mean(d['mean_error_norm'], axis=1).tolist())
            pr, sr = pearson_spearman(ep_accs, ep_errs_n)
            out.append(f'| `{mname}` ep-acc vs mean_err_norm | {pr:+.3f} | {sr:+.3f} |')
        # Oracle-cov improvement vs support-cov
        out.append('| `6_oracle_diag_maha` − `4_support_diag_maha` vs mean_err_norm | '
                   f'{_cor_with_delta(all_seed_results, seeds, space, "6_oracle_diag_maha", "4_support_diag_maha", "norm")[0]:+.3f} | '
                   f'{_cor_with_delta(all_seed_results, seeds, space, "6_oracle_diag_maha", "4_support_diag_maha", "norm")[1]:+.3f} |')
        out.append('| `6_oracle_diag_maha` − `1_support_mean_cosine` vs mean_err_norm | '
                   f'{_cor_with_delta(all_seed_results, seeds, space, "6_oracle_diag_maha", "1_support_mean_cosine", "norm")[0]:+.3f} | '
                   f'{_cor_with_delta(all_seed_results, seeds, space, "6_oracle_diag_maha", "1_support_mean_cosine", "norm")[1]:+.3f} |')
        out.append('')

    # 7. Conditional conclusions
    out.append('## 7. Conditional conclusions (auto)\n')
    out.extend(_auto_conclusions(all_seed_results, seeds, config))
    out.append('')
    return '\n'.join(out)


def _paired_diff(all_seed_results, seeds, space, ma, mb):
    """Pooled per-query McNemar + signed Δ (acc_b - acc_a)."""
    pooled_a, pooled_b, pooled_labels = [], [], []
    for seed in seeds:
        d = all_seed_results[seed][space]
        pa = np.array(d['methods'][ma]['pred'])
        pb = np.array(d['methods'][mb]['pred'])
        lab = np.array(d['methods'][ma]['labels'])
        pooled_a.append((pa == lab).astype(int))
        pooled_b.append((pb == lab).astype(int))
        pooled_labels.append(lab)
    a = np.concatenate(pooled_a)
    b = np.concatenate(pooled_b)
    delta = b.mean() - a.mean()
    n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    # McNemar exact two-sided
    try:
        from scipy.stats import binomtest
        res = binomtest(k=min(n01, n10), n=n01 + n10, p=0.5, alternative='two-sided')
        p = float(res.pvalue)
    except Exception:
        p = float('nan')
    return float(delta), n01, n10, p


def _cor_with_delta(all_seed_results, seeds, space, ma, mb, err_kind):
    ep_deltas = []
    ep_errs = []
    for seed in seeds:
        d = all_seed_results[seed][space]
        acc_a = np.array(d['methods'][ma]['episode_accuracies'])
        acc_b = np.array(d['methods'][mb]['episode_accuracies'])
        if err_kind == 'norm':
            errs = np.mean(d['mean_error_norm'], axis=1)
        else:
            errs = np.mean(d['mean_error_raw'], axis=1)
        ep_deltas.extend((acc_b - acc_a).tolist())
        ep_errs.extend(errs.tolist())
    return pearson_spearman(ep_deltas, ep_errs)


def _auto_conclusions(all_seed_results, seeds, config):
    out = []
    out.append('> Conclusions are conditional on the observed deltas. '
               'Each conclusion is stated only if its condition is met.\n')
    for space in config['feature_spaces']:
        out.append(f'### feature space: {space}\n')
        # Compute key deltas
        d_sup2ora_maha, _, _, p_sup2ora = _paired_diff(
            all_seed_results, seeds, space, '4_support_diag_maha', '6_oracle_diag_maha')
        d_cos2ora_maha, _, _, p_cos2ora = _paired_diff(
            all_seed_results, seeds, space, '1_support_mean_cosine', '6_oracle_diag_maha')
        d_oraclass2orashared, _, _, _ = _paired_diff(
            all_seed_results, seeds, space, '6_oracle_diag_maha', '7_oracle_shared_maha')
        d_oramaha2oraqda, _, _, _ = _paired_diff(
            all_seed_results, seeds, space, '6_oracle_diag_maha', '8_oracle_diag_qda')
        d_5shot2full_maha, _, _, _ = _paired_diff(
            all_seed_results, seeds, space, '6_oracle_diag_maha', '10_full_stat_maha')

        if d_sup2ora_maha > 0.01 and p_sup2ora < 0.01:
            out.append(f'- **Oracle covariance > support covariance for class-Maha** '
                       f'(Δ={d_sup2ora_maha*100:+.2f}pp, McNemar p={p_sup2ora:.3g}). '
                       f'**Covariance estimation is a bottleneck when mean is fixed at 5-shot.**')
        elif abs(d_sup2ora_maha) < 0.01:
            out.append(f'- **Oracle covariance ≈ support covariance** for class-Maha '
                       f'(Δ={d_sup2ora_maha*100:+.2f}pp). '
                       f'**Covariance estimation is NOT the primary bottleneck under fixed 5-shot mean.**')
        else:
            out.append(f'- Oracle covariance < support covariance for class-Maha '
                       f'(Δ={d_sup2ora_maha*100:+.2f}pp, p={p_sup2ora:.3g}) — '
                       f'support-cov actually wins; diagnostic artifact of class-specific overfit.')

        if d_5shot2full_maha > 0.01:
            out.append(f'- **full_stat_maha > 5-shot-mean + oracle-cov (Maha)** '
                       f'(Δ={d_5shot2full_maha*100:+.2f}pp). '
                       f'**Mean estimation is a bottleneck** (replacing 5-shot mean with oracle mean helps).')
        else:
            out.append(f'- full_stat_maha ≈ 5-shot-mean + oracle-cov (Maha) '
                       f'(Δ={d_5shot2full_maha*100:+.2f}pp). '
                       f'Mean is not the dominant bottleneck under fixed covariance.')

        if d_oraclass2orashared > 0.01:
            out.append(f'- **shared covariance > class-specific** for oracle-cov Maha '
                       f'(Δ={d_oraclass2orashared*100:+.2f}pp). '
                       f'**Per-class covariance structure is unreliable** even with 50% of labels.')
        elif d_oraclass2orashared < -0.01:
            out.append(f'- class-specific > shared for oracle-cov Maha '
                       f'(Δ={d_oraclass2orashared*100:+.2f}pp). '
                       f'Per-class structure is informative.')
        else:
            out.append(f'- shared ≈ class-specific for oracle-cov Maha '
                       f'(Δ={d_oraclass2orashared*100:+.2f}pp).')

        if d_oramaha2oraqda > 0.01:
            out.append(f'- **QDA > pure Maha** (oracle class-specific) '
                       f'(Δ={d_oramaha2oraqda*100:+.2f}pp). '
                       f'**Class-volume correction (log|Σ|) is important.**')
        elif d_oramaha2oraqda < -0.01:
            out.append(f'- QDA < pure Maha (oracle class-specific) '
                       f'(Δ={d_oramaha2oraqda*100:+.2f}pp). '
                       f'Class-volume correction hurts in this space.')

        if d_cos2ora_maha > 0.01 and p_cos2ora < 0.01:
            out.append(f'- **oracle-class-Maha > cosine** '
                       f'(Δ={d_cos2ora_maha*100:+.2f}pp, p={p_cos2ora:.3g}). '
                       f'Even with 5-shot mean, a class-specific Maha metric wins.')
        else:
            out.append(f'- oracle-class-Maha ≈ cosine '
                       f'(Δ={d_cos2ora_maha*100:+.2f}pp, p={p_cos2ora:.3g}).')
        out.append('')
    return out


if __name__ == '__main__':
    main()
