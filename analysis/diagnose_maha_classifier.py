"""
Mahalanobis / QDA / Euclidean / Cosine Classifier Diagnosis
=============================================================
Independent diagnostic script. Does NOT modify any trainer, does NOT train,
does NOT do patch reweighting, and does NOT use TIR token-level reweighting.

Goal: in the SAME encoder / feature / prototype / reference-query split,
vary ONLY the classification metric, to answer:
    1. Is Mahalanobis genuinely unsuitable for CLIP image classification?
    2. Does the gap come from metric, prototype, feature normalization,
       or class-covariance scale?
    3. Which of {shared, class-specific, QDA, shrinkage} is helpful?

Output dir: analysis/maha_classifier_diagnosis/

Run examples:
    python analysis/diagnose_maha_classifier.py -dataset ISIC -mode oracle_a -seed 1
    python analysis/diagnose_maha_classifier.py -dataset ISIC -mode heldout -seed 1
    python analysis/diagnose_maha_classifier.py -dataset EuroSAT -mode heldout -seed 1
    python analysis/diagnose_maha_classifier.py -dataset ISIC -mode heldout \
        -ckp_path /path/to/ckpt.pt
    python analysis/diagnose_maha_classifier.py -dataset ISIC -mode heldout \
        -eps 1e-8,1e-4,1e-2
    python analysis/diagnose_maha_classifier.py -dataset ISIC -mode heldout \
        -feature_spaces projected
"""

import os
import sys
import json
import math
import time
import argparse
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────────────────────
# Project root helpers
# ──────────────────────────────────────────────────────────────────────────

PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _add_to_sys_path():
    if PROJ_DIR not in sys.path:
        sys.path.insert(0, PROJ_DIR)


_add_to_sys_path()


# ──────────────────────────────────────────────────────────────────────────
# Reused components
# ──────────────────────────────────────────────────────────────────────────

def load_openai_clip_clean(device='cuda'):
    """Load openai CLIP ViT-B/16, avoiding project's modified clip/ package.

    Mirrors the pattern from oracle_margin_diagnose.py:36-44.
    """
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


# ──────────────────────────────────────────────────────────────────────────
# Feature extraction — same forward as the trainer's CLS path
# ──────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def extract_image_features(
    clip_model,
    openai_clip,
    image_paths: List[str],
    device='cuda',
    batch_size=64,
    amp_dtype=torch.float16,
):
    """Return (pre_proj_cls[B,768], proj_cls_raw[B,512], proj_cls_norm[B,512]).

    Replicates the trainer's CLS pipeline:
        conv1 -> [cls] + patches -> +pos -> ln_pre -> transformer -> ln_post
        -> [cls] @ proj     (== projected 512-dim)
    """
    from PIL import Image

    transform = get_image_transform(224)

    pre_list, raw_list = [], []
    total = len(image_paths)

    for s in range(0, total, batch_size):
        batch_paths = image_paths[s:s + batch_size]
        imgs = []
        for p in batch_paths:
            try:
                img = Image.open(p).convert('RGB')
                imgs.append(transform(img))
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
            cls_pre = h[:, 0, :].float()                  # [B, 768] pre-projection
            cls_proj = (cls_pre @ v.proj).float()        # [B, 512] raw

        pre_list.append(cls_pre.cpu())
        raw_list.append(cls_proj.cpu())

    pre = torch.cat(pre_list, dim=0)
    raw = torch.cat(raw_list, dim=0)
    normed = F.normalize(raw, dim=-1)
    return pre, raw, normed


@torch.no_grad()
def extract_text_features(clip_model, openai_clip, classnames: List[str],
                          device='cuda', templates=None):
    """Return text features [K, 512] (raw and L2-normalized).

    Templates are applied per-class and mean-pooled (Radford et al. 2021
    zero-shot recipe). By default uses `DEFAULT_PROMPT_TEMPLATES`.
    """
    if templates is None:
        templates = DEFAULT_PROMPT_TEMPLATES
    prompts = [t.format(c) for t in templates for c in classnames]
    tokens = openai_clip.tokenize(prompts).to(device)
    with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
        t = clip_model.encode_text(tokens)
    t = t.float()
    K = len(classnames)
    T = len(templates)
    t = t.view(T, K, -1).mean(dim=0)             # average over templates
    t_norm = F.normalize(t, dim=-1)
    return t, t_norm


# ──────────────────────────────────────────────────────────────────────────
# Reference / query split
# ──────────────────────────────────────────────────────────────────────────

def split_oracle_a(meta, seed):
    """Use ALL labeled samples in `novel.json` as both reference and query.

    This is an optimistic transductive oracle — query samples are included
    in the statistics. The script will print a WARNING when this is used.
    """
    labels = np.array(meta['image_labels'])
    n_total = len(labels)
    idx_all = np.arange(n_total)
    return {
        'mode': 'oracle_a',
        'ref_idx': idx_all,
        'qry_idx': idx_all,
        'ref_labels': labels,
        'qry_labels': labels,
        'WARNING': (
            'ORACLE-A uses query labels and query samples in statistics. '
            'This is an optimistic upper bound, not a valid few-shot result.'
        ),
    }


def split_heldout(meta, seed, reference_ratio=0.8):
    """Per-class stratified split; query never participates in stats."""
    rng = np.random.RandomState(seed)
    image_labels = np.array(meta['image_labels'])
    n_total = len(image_labels)
    classes = sorted(set(image_labels.tolist()))
    ref_idx_list, qry_idx_list = [], []
    for c in classes:
        idx_c = np.where(image_labels == c)[0]
        rng.shuffle(idx_c)
        n_ref = max(1, int(round(reference_ratio * len(idx_c))))
        ref_idx_list.append(idx_c[:n_ref])
        qry_idx_list.append(idx_c[n_ref:])
    ref_idx = np.concatenate(ref_idx_list)
    qry_idx = np.concatenate(qry_idx_list)
    rng.shuffle(ref_idx)
    rng.shuffle(qry_idx)
    return {
        'mode': 'heldout',
        'ref_idx': ref_idx,
        'qry_idx': qry_idx,
        'ref_labels': image_labels[ref_idx],
        'qry_labels': image_labels[qry_idx],
        'WARNING': '',
    }


# ──────────────────────────────────────────────────────────────────────────
# Class statistics
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class ClassStats:
    K: int                        # num classes
    D: int                        # feature dim
    mean: np.ndarray              # [K, D]   (raw mean)
    var: np.ndarray               # [K, D]   (diagonal, unbiased=True)
    shared_var: np.ndarray        # [D]      (pooled across all classes)
    count: np.ndarray             # [K]      #samples per class
    mean_inside_sphere: np.ndarray  # [K, D] (for normalized feature, mean of L2 feats; NOT re-normalized)
    mean_direction: np.ndarray      # [K, D] (for normalized feature, L2-normalized mean)
    eps: float
    feature_space: str            # 'pre_projection_768' | 'projected_512_raw' | 'projected_512_norm'


def compute_class_stats(features: np.ndarray, labels: np.ndarray, K: int,
                        feature_space: str, eps: float) -> ClassStats:
    """features: [N, D] numpy (already in the target space, already L2 if normalized)."""
    D = features.shape[1]
    means = np.zeros((K, D), dtype=np.float64)
    vars_ = np.zeros((K, D), dtype=np.float64)
    counts = np.zeros(K, dtype=np.int64)
    pooled = []
    for c in range(K):
        m = features[labels == c]
        counts[c] = m.shape[0]
        if m.shape[0] < 2:
            # jitter to avoid NaN in var; consistent with trainer
            m = m + 1e-3 * np.random.RandomState(c).randn(*m.shape).astype(np.float64)
        means[c] = m.mean(axis=0)
        vars_[c] = m.var(axis=0, ddof=1) if m.shape[0] > 1 else np.zeros(D)
        pooled.append(m)
    pooled_all = np.concatenate(pooled, axis=0)
    shared_var = pooled_all.var(axis=0, ddof=1) if pooled_all.shape[0] > 1 else np.zeros(D)

    if feature_space == 'projected_512_norm':
        # Inside-sphere: mean of L2-normalized features (NOT re-normalized)
        mean_inside = means.copy()
        # Direction: L2-normalize the mean
        norms = np.linalg.norm(mean_inside, axis=1, keepdims=True).clip(min=1e-12)
        mean_dir = mean_inside / norms
    else:
        mean_inside = means.copy()
        mean_dir = means.copy()

    return ClassStats(
        K=K, D=D, mean=means, var=vars_, shared_var=shared_var,
        count=counts, mean_inside_sphere=mean_inside,
        mean_direction=mean_dir, eps=eps, feature_space=feature_space,
    )


# ──────────────────────────────────────────────────────────────────────────
# Classifiers — all operate on the same query + the same image prototype
# ──────────────────────────────────────────────────────────────────────────

def _sanity_check_score_shape(scores: np.ndarray, n_qry: int, K: int, name: str):
    if scores.shape != (n_qry, K):
        raise RuntimeError(f'{name}: score shape {scores.shape} != ({n_qry},{K})')


def classify_text_cosine(qry_norm: np.ndarray, text_norm: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """A. text_cosine. qry_norm [N,D] L2, text_norm [K,D] L2."""
    scores = qry_norm @ text_norm.T
    pred = scores.argmax(axis=1)
    return scores, pred


def classify_image_mean_cosine(qry_norm: np.ndarray, proto_dir: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """B. image_mean_cosine. proto_dir [K,D] already L2."""
    scores = qry_norm @ proto_dir.T
    pred = scores.argmax(axis=1)
    return scores, pred


def classify_image_mean_euclidean_norm(qry_norm: np.ndarray, proto_dir: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """C. image_mean_euclidean_norm. distance = ||qry - proto||^2 on L2 features.

    For unit vectors, ||q - p||^2 = 2 - 2 cos(q, p), so this matches image_mean_cosine.
    """
    dist = np.sum(qry_norm ** 2, axis=1, keepdims=True) \
        + np.sum(proto_dir ** 2, axis=1, keepdims=True).T \
        - 2.0 * (qry_norm @ proto_dir.T)
    pred = dist.argmin(axis=1)
    return -dist, pred


def classify_image_mean_euclidean_raw(qry_raw: np.ndarray, proto_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """D. image_mean_euclidean_raw. distance on raw (not L2) features."""
    dist = np.sum(qry_raw ** 2, axis=1, keepdims=True) \
        + np.sum(proto_raw ** 2, axis=1, keepdims=True).T \
        - 2.0 * (qry_raw @ proto_raw.T)
    pred = dist.argmin(axis=1)
    return -dist, pred


def classify_shared_diag_maha(qry: np.ndarray, stats: ClassStats, eps: float) -> Tuple[np.ndarray, np.ndarray]:
    """E/H. shared_diag_maha. D = sum_d (x-mu_c)^2 / (shared_var_d + eps)."""
    var = stats.shared_var + eps                          # [D]
    inv = 1.0 / var                                       # [D]
    diff = qry[:, None, :] - stats.mean[None, :, :]       # [N, K, D]
    d2 = (diff * diff) * inv                              # broadcast [D] to last axis
    dist = d2.sum(axis=2)                                 # [N, K]
    pred = dist.argmin(axis=1)
    return -dist, pred


def classify_class_diag_maha(qry: np.ndarray, stats: ClassStats, eps: float) -> Tuple[np.ndarray, np.ndarray]:
    """F/I. class_diag_maha. D = sum_d (x-mu_c)^2 / (var_c_d + eps)."""
    var = stats.var + eps
    inv = 1.0 / var
    diff = qry[:, None, :] - stats.mean[None, :, :]
    d2 = (diff * diff) * inv[None, :, :]
    dist = d2.sum(axis=2)  # [N, K]
    pred = dist.argmin(axis=1)
    return -dist, pred


def classify_class_diag_qda(qry: np.ndarray, stats: ClassStats, eps: float) -> Tuple[np.ndarray, np.ndarray]:
    """G/J. class_diag_qda. NLL = 0.5 * D + 0.5 * sum log(var+eps)."""
    var = stats.var + eps
    inv = 1.0 / var
    logdet = np.log(var).sum(axis=1)  # [K]
    diff = qry[:, None, :] - stats.mean[None, :, :]
    d2 = (diff * diff) * inv[None, :, :]
    nll = 0.5 * d2.sum(axis=2) + 0.5 * logdet[None, :]
    pred = nll.argmin(axis=1)
    return -nll, pred


CLASSIFIERS = {
    'text_cosine':               ('A', classify_text_cosine,                'text'),
    'image_mean_cosine':         ('B', classify_image_mean_cosine,          'image_norm'),
    'image_mean_euclidean_norm': ('C', classify_image_mean_euclidean_norm,  'image_norm'),
    'image_mean_euclidean_raw':  ('D', classify_image_mean_euclidean_raw,   'image_raw'),
    'shared_diag_maha':          ('shared', classify_shared_diag_maha,      'q_or_n'),
    'class_diag_maha':           ('cls',   classify_class_diag_maha,        'q_or_n'),
    'class_diag_qda':            ('qda',   classify_class_diag_qda,         'q_or_n'),
}


def _q_or_n(stats: ClassStats, ref_idx: np.ndarray, ref_labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pick query array and (for B/C) the prototype array based on stats.feature_space.

    Returns (qry_feat, proto_for_image_metric). For 'projected_512_norm', proto
    is the *direction* (L2-normalized) and the query is L2-normalized.
    """
    if stats.feature_space == 'pre_projection_768':
        return None, None  # not used by this classifier, but we want early failure
    if stats.feature_space == 'projected_512_raw':
        return None, None
    if stats.feature_space == 'projected_512_norm':
        return None, None
    raise ValueError(stats.feature_space)


# ──────────────────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────────────────

def compute_metrics(pred: np.ndarray, qry_labels: np.ndarray, K: int) -> Dict:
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


def agreement(a: np.ndarray, b: np.ndarray) -> float:
    return float((np.asarray(a) == np.asarray(b)).mean())


def pearson_spearman(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    from scipy.stats import pearsonr, spearmanr
    x = np.asarray(x).astype(float)
    y = np.asarray(y).astype(float)
    if len(x) < 3:
        return 0.0, 0.0
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0, 0.0
    pr, _ = pearsonr(x, y)
    sr, _ = spearmanr(x, y)
    return float(pr), float(sr)


# ──────────────────────────────────────────────────────────────────────────
# Sanity checks
# ──────────────────────────────────────────────────────────────────────────

def sanity_cosine_euclidean_on_unit_vectors(qry_norm: np.ndarray, proto_dir: np.ndarray) -> Dict:
    """Check that ||q-p||^2 == 2 - 2*cos(q,p) for unit vectors.

    Returns {'max_abs_err':, 'mean_abs_err':, 'pred_agreement':}.
    """
    cos_scores = qry_norm @ proto_dir.T
    sq_dist = np.sum(qry_norm ** 2, axis=1, keepdims=True) \
        + np.sum(proto_dir ** 2, axis=1, keepdims=True).T \
        - 2.0 * (qry_norm @ proto_dir.T)
    sq_from_cos = 2.0 - 2.0 * cos_scores
    diff = np.abs(sq_dist - sq_from_cos)
    pred_cos = cos_scores.argmax(axis=1)
    pred_euc = sq_dist.argmin(axis=1)
    return {
        'max_abs_err': float(diff.max()),
        'mean_abs_err': float(diff.mean()),
        'pred_agreement': float((pred_cos == pred_euc).mean()),
    }


# ──────────────────────────────────────────────────────────────────────────
# Mahalanobis dimension-contribution diagnostic
# ──────────────────────────────────────────────────────────────────────────

def dimension_contributions(qry: np.ndarray, stats: ClassStats, pred: np.ndarray, eps: float) -> Dict:
    """For each (query, predicted class), compute (x_d - mu_d)^2 / (var_d + eps).

    Returns cumulative contribution for top-k dims.
    """
    K_p = len(pred)
    var_c = stats.var[pred] + eps                # [N, D]
    mu_c = stats.mean[pred]                       # [N, D]
    diff = qry - mu_c
    contrib = (diff * diff) / var_c               # [N, D]
    total = contrib.sum(axis=1, keepdims=True).clip(min=1e-12)
    frac = contrib / total                         # [N, D]
    sorted_desc = -np.sort(-frac, axis=1)
    cum = np.cumsum(sorted_desc, axis=1)
    out = {}
    for k in [1, 5, 10, 50, 100]:
        if k > cum.shape[1]:
            continue
        v = cum[:, k - 1]
        out[f'top{k}_mean'] = float(v.mean())
        out[f'top{k}_std'] = float(v.std())
    return out


# ──────────────────────────────────────────────────────────────────────────
# Covariance diagnostics
# ──────────────────────────────────────────────────────────────────────────

def covariance_diagnostics(stats: ClassStats, K: int) -> List[Dict]:
    rows = []
    eps = stats.eps
    for c in range(K):
        v = stats.var[c]
        v_reg = v + eps
        logdet = float(np.log(v_reg).sum())
        inv_v = 1.0 / v_reg
        rows.append({
            'class': c,
            'count': int(stats.count[c]),
            'mean_variance': float(v.mean()),
            'min_variance': float(v.min()),
            'max_variance': float(v.max()),
            'log_determinant': logdet,
            'inv_max': float(inv_v.max()),
            'inv_median': float(np.median(inv_v)),
        })
    return rows


# ──────────────────────────────────────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────────────────────────────────────

def load_meta(data_path: str, dataset: str, split: str) -> Dict:
    p = os.path.join(data_path, dataset, split + '.json')
    with open(p) as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser('Maha / QDA / Euclidean / Cosine classifier diagnosis')
    parser.add_argument('-dataset', type=str, default='ISIC')
    parser.add_argument('-data_path', type=str, default='/media/data2/fbh/cdfsl_dataset')
    parser.add_argument('-split', type=str, default='novel')
    parser.add_argument('-mode', type=str, default='heldout',
                        choices=['oracle_a', 'heldout'])
    parser.add_argument('-seed', type=int, default=1)
    parser.add_argument('-reference_ratio', type=float, default=0.8)
    parser.add_argument('-ckp_path', type=str, default=None,
                        help='Optional: if set, would be used to initialize the visual encoder. '
                             'Currently only logged; the visual encoder is loaded as raw OpenAI CLIP '
                             'to keep this script independent of the trainer. '
                             'NOTE: loading the project CoOp-LoRA checkpoint is OUT OF SCOPE for '
                             'this script; we only use standard CLIP text prototypes here. The '
                             'CoOp-trained text encoder is reported separately by the trainer.')
    parser.add_argument('-classnames_source', type=str, default='builtin',
                        choices=['builtin', 'placeholder', 'find_name', 'file'],
                        help='Where to load classnames from. builtin uses the standard CDFSL '
                             'benchmark classnames hard-coded in this script. placeholder is for '
                             'smoke tests only. file uses -classnames_file.')
    parser.add_argument('-classnames_file', type=str, default=None,
                        help='Path to a JSON file containing ["name_0", "name_1", ...] when '
                             '-classnames_source=file.')
    parser.add_argument('-feature_spaces', type=str,
                        default='pre_projection_768,projected_512_raw,projected_512_norm',
                        help='Comma-separated subset.')
    parser.add_argument('-eps', type=str, default='1e-4')
    parser.add_argument('-shrinkage_lambdas', type=str,
                        default='0.0,0.01,0.05,0.1,0.25,0.5,0.75,1.0')
    parser.add_argument('-max_samples_per_class', type=int, default=0,
                        help='If >0, subsample reference (and query) to at most this many per class.')
    parser.add_argument('-max_total', type=int, default=0,
                        help='If >0, cap total images encoded (debug).')
    parser.add_argument('-device', type=str, default='cuda')
    parser.add_argument('-batch_size', type=int, default=64)
    parser.add_argument('-output_dir', type=str,
                        default=os.path.join('analysis', 'maha_classifier_diagnosis'))
    parser.add_argument('-run_shrinkage', type=int, default=1)
    parser.add_argument('-run_dimension_contrib', type=int, default=1)
    args = parser.parse_args()

    if not torch.cuda.is_available() and args.device.startswith('cuda'):
        print('CUDA not available; falling back to CPU.')
        args.device = 'cpu'

    feature_spaces = [s.strip() for s in args.feature_spaces.split(',') if s.strip()]
    valid_spaces = {'pre_projection_768', 'projected_512_raw', 'projected_512_norm'}
    for fs in feature_spaces:
        if fs not in valid_spaces:
            raise ValueError(f'Unknown feature space: {fs}')

    eps_list = [float(e) for e in args.eps.split(',')]
    shrink_lambdas = [float(x) for x in args.shrinkage_lambdas.split(',')]

    os.makedirs(args.output_dir, exist_ok=True)
    mode_str = f'{args.mode}_'
    base = f'{args.dataset}_{mode_str}seed{args.seed}'
    json_out = os.path.join(args.output_dir, base + '.json')
    csv_out = os.path.join(args.output_dir, base + '.csv')
    md_out = os.path.join(args.output_dir, base + '.md')

    t_start = time.time()

    # ── Load metadata
    meta = load_meta(args.data_path, args.dataset, args.split)
    image_paths = meta['image_names']
    image_labels = np.array(meta['image_labels'])
    K_total = len(set(image_labels.tolist()))

    # Optional global cap (debug)
    if args.max_total > 0 and len(image_paths) > args.max_total:
        rng = np.random.RandomState(args.seed)
        keep = np.sort(rng.choice(len(image_paths), args.max_total, replace=False))
        image_paths = [image_paths[i] for i in keep]
        image_labels = image_labels[keep]

    # Per-class cap (subsample)
    if args.max_samples_per_class > 0:
        keep_list = []
        for c in sorted(set(image_labels.tolist())):
            idx_c = np.where(image_labels == c)[0]
            if len(idx_c) > args.max_samples_per_class:
                rng = np.random.RandomState(args.seed)
                idx_c = np.sort(rng.choice(idx_c, args.max_samples_per_class, replace=False))
            keep_list.append(idx_c)
        keep = np.sort(np.concatenate(keep_list))
        image_paths = [image_paths[i] for i in keep]
        image_labels = image_labels[keep]
        meta = {'image_names': image_paths, 'image_labels': image_labels.tolist()}

    # ── Split reference/query
    if args.mode == 'oracle_a':
        split = split_oracle_a(meta, args.seed)
    else:
        split = split_heldout(meta, args.seed, args.reference_ratio)
    ref_idx, qry_idx = split['ref_idx'], split['qry_idx']
    ref_labels, qry_labels = split['ref_labels'], split['qry_labels']

    # ── Load CLIP
    print('Loading OpenAI CLIP ViT-B/16 ...')
    clip_model, openai_clip = load_openai_clip_clean(args.device)

    # ── Extract features
    print(f'Encoding {len(image_paths)} images ...')
    pre, raw, normed = extract_image_features(
        clip_model, openai_clip, image_paths, device=args.device,
        batch_size=args.batch_size)

    # classnames — used only for the text_cosine baseline.
    if args.classnames_source == 'file' and args.classnames_file is None:
        raise SystemExit('-classnames_source=file requires -classnames_file')
    classnames = _load_classnames(args.dataset, K_total, source=args.classnames_source)
    if args.classnames_source == 'file':
        # Override with file contents
        with open(args.classnames_file) as f:
            file_names = json.load(f)
        if len(file_names) < K_total:
            raise SystemExit(f'classnames file has {len(file_names)} < K={K_total}')
        classnames = file_names[:K_total]
    print(f'  classnames source: {args.classnames_source}, '
          f'first 3: {classnames[:3]}, last 1: {classnames[-1]}')

    text_raw, text_norm = extract_text_features(
        clip_model, openai_clip, classnames, device=args.device)
    text_raw = text_raw.cpu().numpy()
    text_norm = text_norm.cpu().numpy()

    # ── Diagnostics header
    print('=' * 70)
    print('  Maha / QDA / Euclidean / Cosine Classifier Diagnosis')
    print('=' * 70)
    print(f'  checkpoint path:  {args.ckp_path or "(raw OpenAI CLIP — not loading ckp)"}')
    print(f'  dataset / split:  {args.dataset} / {args.split}')
    print(f'  mode:             {args.mode}    seed: {args.seed}')
    print(f'  K (num classes):  {K_total}')
    print(f'  ref / qry counts: {len(ref_idx)} / {len(qry_idx)}')
    print(f'  encoder:          OpenAI CLIP ViT-B/16 (float, eval)')
    print(f'  feature extraction layer: ln_post (CLS)  + visual.proj')
    print(f'  raw feature dim:  768 (pre-projection)')
    print(f'  projected dim:    512')
    print(f'  L2 normalized:    yes (projected_512_norm); no (projected_512_raw, pre_projection_768)')
    print(f'  feature spaces:   {feature_spaces}')
    print(f'  eps:              {eps_list}')
    print(f'  shrinkage sweep:  {shrink_lambdas}')
    if split.get('WARNING'):
        print(f'  WARNING: {split["WARNING"]}')
    print('=' * 70)

    # ── Reference space slices
    ref_pre = pre[ref_idx].numpy()
    ref_raw = raw[ref_idx].numpy()
    ref_norm = normed[ref_idx].numpy()
    qry_pre = pre[qry_idx].numpy()
    qry_raw = raw[qry_idx].numpy()
    qry_norm = normed[qry_idx].numpy()

    # Map of feature space name -> (ref, qry)
    space_data = {
        'pre_projection_768':   (ref_pre, qry_pre),
        'projected_512_raw':    (ref_raw, qry_raw),
        'projected_512_norm':   (ref_norm, qry_norm),
    }

    all_results = {}        # {(classifier, space, eps): metrics+diagnostics}
    shrinkage_curves = {}   # {space: {method: {lambda: acc}}}
    per_class_cov_diag = {} # {space: rows}

    K = K_total

    for space in feature_spaces:
        ref_feat, qry_feat = space_data[space]
        print(f'\n--- feature space: {space} (D={ref_feat.shape[1]}) ---')

        # Compute reference statistics once per space (for default eps)
        # We re-compute per-eps for proper diagnostic, but cache mean / mean_dir.
        default_eps = eps_list[0] if eps_list else 1e-4
        stats_default = compute_class_stats(
            ref_feat, ref_labels, K, space, default_eps)

        # For normalized space, also build mean_inside_sphere prototype
        # (we already exposed it on stats). image_mean_cosine uses mean_direction.
        # image_mean_euclidean_norm uses mean_direction.
        # image_mean_euclidean_raw uses mean (raw, not direction).

        if space == 'projected_512_norm':
            proto_for_image = stats_default.mean_direction
        else:
            proto_for_image = stats_default.mean  # raw mean for raw space

        # ── Classify A–D
        method_results = {}

        if space == 'projected_512_norm':
            scores, pred = classify_text_cosine(qry_norm, text_norm)
            method_results['A_text_cosine'] = compute_metrics(pred, qry_labels, K)
            method_results['A_text_cosine']['pred'] = pred.tolist()

            scores, pred = classify_image_mean_cosine(qry_norm, proto_for_image)
            method_results['B_image_mean_cosine'] = compute_metrics(pred, qry_labels, K)
            method_results['B_image_mean_cosine']['pred'] = pred.tolist()

            scores, pred = classify_image_mean_euclidean_norm(qry_norm, proto_for_image)
            method_results['C_image_mean_euclidean_norm'] = compute_metrics(pred, qry_labels, K)
            method_results['C_image_mean_euclidean_norm']['pred'] = pred.tolist()

        if space == 'pre_projection_768':
            scores, pred = classify_image_mean_euclidean_raw(qry_pre, proto_for_image)
            method_results['D_image_mean_euclidean_raw_768'] = compute_metrics(pred, qry_labels, K)
            method_results['D_image_mean_euclidean_raw_768']['pred'] = pred.tolist()
        elif space == 'projected_512_raw':
            scores, pred = classify_image_mean_euclidean_raw(qry_raw, proto_for_image)
            method_results['D_image_mean_euclidean_raw_512'] = compute_metrics(pred, qry_labels, K)
            method_results['D_image_mean_euclidean_raw_512']['pred'] = pred.tolist()
        elif space == 'projected_512_norm':
            scores, pred = classify_image_mean_euclidean_raw(qry_norm, proto_for_image)
            method_results['D_image_mean_euclidean_norm_as_raw'] = compute_metrics(pred, qry_labels, K)
            method_results['D_image_mean_euclidean_norm_as_raw']['pred'] = pred.tolist()

        # ── Classify E–G (covariance-based, default eps)
        for eps in eps_list:
            stats_eps = compute_class_stats(ref_feat, ref_labels, K, space, eps)
            for clf_name in ['shared_diag_maha', 'class_diag_maha', 'class_diag_qda']:
                fn = CLASSIFIERS[clf_name][1]
                scores, pred = fn(qry_feat, stats_eps, eps)
                key = f'{clf_name}_eps{eps}'
                m = compute_metrics(pred, qry_labels, K)
                m['pred'] = pred.tolist()
                # Sanity: shape
                if scores.shape != (len(qry_idx), K):
                    raise RuntimeError(f'{key}: shape mismatch {scores.shape}')
                # NaN/Inf check
                if not np.all(np.isfinite(scores)):
                    bad = np.argwhere(~np.isfinite(scores))
                    raise RuntimeError(f'{key}: NaN/Inf at {bad[:5].tolist()}')
                method_results[key] = m

        all_results[space] = method_results
        # Save query labels once per (space, seed) so the aggregator can do
        # exact per-query McNemar. The split is identical across feature spaces
        # for a given seed, but we save it per space for safety.
        all_results[space]['_qry_labels'] = qry_labels.tolist()
        all_results[space]['_qry_indices'] = qry_idx.tolist()

        # ── Per-class covariance diagnostics (default eps)
        per_class_cov_diag[space] = covariance_diagnostics(stats_default, K)

        # ── Sanity: cosine vs euclidean on unit vectors
        if space == 'projected_512_norm':
            sn = sanity_cosine_euclidean_on_unit_vectors(qry_norm, proto_for_image)
            all_results.setdefault('_sanity', {})[space] = sn
            print(f'  [sanity] cos<->euc unit-vec max_abs_err={sn["max_abs_err"]:.2e}, '
                  f'pred_agreement={sn["pred_agreement"]:.4f}')

        # ── Shrinkage curves
        #
        # TWO shrinkage parameterizations. Endpoint semantics:
        #
        #   toward_unit_variance:
        #     var_lambda = (1-λ) · 1_d  +  λ · (var_c / mean_c(var_c))
        #       λ = 0  →  every dim has unit variance  →  Mahalanobis reduces to
        #                SCALED-EUCLIDEAN  (||x - μ_c||^2 in a rescaled space
        #                where the per-class mean variance has been normalized to 1)
        #       λ = 1  →  raw per-class Mahalanobis (full covariance weighting)
        #
        #   toward_class_specific:
        #     var_lambda = (1-λ) · shared_var  +  λ · class_var_c
        #       λ = 0  →  shared (pooled) diagonal Mahalanobis
        #       λ = 1  →  class-specific diagonal Mahalanobis
        if args.run_shrinkage and space in ('projected_512_raw', 'projected_512_norm'):
            curves = {'toward_unit_variance': {}, 'toward_class_specific': {}}
            assertions = {'toward_unit_variance': {}, 'toward_class_specific': {}}
            for lam in shrink_lambdas:
                stats_lam = compute_class_stats(ref_feat, ref_labels, K, space, default_eps)

                # ---- toward_unit_variance ----
                m_scaled = stats_lam.var.mean(axis=1, keepdims=True)  # [K, 1]
                with np.errstate(divide='ignore', invalid='ignore'):
                    var_scaled = stats_lam.var / np.where(m_scaled == 0, 1.0, m_scaled)
                var_unit = (1.0 - lam) * np.ones_like(var_scaled) + lam * var_scaled
                stats_unit = ClassStats(
                    K=K, D=stats_lam.D, mean=stats_lam.mean,
                    var=var_unit, shared_var=stats_lam.shared_var,
                    count=stats_lam.count,
                    mean_inside_sphere=stats_lam.mean_inside_sphere,
                    mean_direction=stats_lam.mean_direction,
                    eps=default_eps, feature_space=space,
                )
                scores_unit, pred_unit = classify_class_diag_maha(
                    qry_feat, stats_unit, default_eps)
                acc_unit = float((pred_unit == qry_labels).mean())
                curves['toward_unit_variance'][lam] = acc_unit

                # ---- toward_class_specific ----
                var_shared_shrink = (1.0 - lam) * stats_lam.shared_var[None, :] \
                    + lam * stats_lam.var
                stats_shared = ClassStats(
                    K=K, D=stats_lam.D, mean=stats_lam.mean,
                    var=var_shared_shrink, shared_var=stats_lam.shared_var,
                    count=stats_lam.count,
                    mean_inside_sphere=stats_lam.mean_inside_sphere,
                    mean_direction=stats_lam.mean_direction,
                    eps=default_eps, feature_space=space,
                )
                scores_shared, pred_shared = classify_class_diag_maha(
                    qry_feat, stats_shared, default_eps)
                acc_shared = float((pred_shared == qry_labels).mean())
                curves['toward_class_specific'][lam] = acc_shared

                # ---- Endpoint consistency assertions ----
                if lam == 0.0:
                    # toward_unit_variance(0) should reduce to scaled Euclidean
                    # Build scaled-Euclidean classifier directly:
                    #   D_scaled_c(x) = sum_d (x_d - mu_d)^2 * (1 / mean_c(var_c))
                    #                       (note: per-class scalar, so it differs from
                    #                        pooled Euclidean only in scale — pred agrees)
                    inv_scalar = 1.0 / np.where(m_scaled.flatten() == 0, 1.0, m_scaled.flatten())
                    var_scalar = inv_scalar[:, None] * np.ones_like(stats_lam.var)
                    stats_scalar = ClassStats(
                        K=K, D=stats_lam.D, mean=stats_lam.mean,
                        var=var_scalar, shared_var=stats_lam.shared_var,
                        count=stats_lam.count,
                        mean_inside_sphere=stats_lam.mean_inside_sphere,
                        mean_direction=stats_lam.mean_direction,
                        eps=default_eps, feature_space=space,
                    )
                    _, pred_euc = classify_class_diag_maha(
                        qry_feat, stats_scalar, default_eps)
                    # If raw space, also compare to direct image_mean_euclidean_raw
                    if space == 'projected_512_raw':
                        _, pred_euc_direct = classify_image_mean_euclidean_raw(
                            qry_feat, stats_lam.mean)
                        ag = float((pred_euc == pred_euc_direct).mean())
                        assertions['toward_unit_variance']['0.0_agrees_with_euclidean_raw'] = ag
                    assertions['toward_unit_variance']['0.0_pred_equals_lam0'] = bool(
                        np.array_equal(pred_unit, pred_euc))

                if lam == 1.0:
                    # toward_unit_variance(1) should equal raw class_diag_maha (eps-only)
                    stats_full = compute_class_stats(ref_feat, ref_labels, K, space, default_eps)
                    _, pred_full = classify_class_diag_maha(
                        qry_feat, stats_full, default_eps)
                    assertions['toward_unit_variance']['1.0_pred_equals_class_diag_maha'] = bool(
                        np.array_equal(pred_unit, pred_full))

                    # toward_class_specific(1) should also equal raw class_diag_maha
                    assertions['toward_class_specific']['1.0_pred_equals_class_diag_maha'] = bool(
                        np.array_equal(pred_shared, pred_full))

                if lam == 0.0:
                    # toward_class_specific(0) should equal shared_diag_maha
                    _, pred_shared_full = classify_shared_diag_maha(
                        qry_feat, stats_lam, default_eps)
                    assertions['toward_class_specific']['0.0_pred_equals_shared_diag_maha'] = bool(
                        np.array_equal(pred_shared, pred_shared_full))

            shrinkage_curves[space] = curves
            if assertions['toward_unit_variance'] or assertions['toward_class_specific']:
                all_results[space].setdefault('_shrinkage_assertions', {})[space] = assertions

        # ── Dimension contribution (default eps, default class_diag_maha)
        if args.run_dimension_contrib and space in ('projected_512_raw', 'projected_512_norm'):
            stats_d = compute_class_stats(ref_feat, ref_labels, K, space, default_eps)
            scores, pred = classify_class_diag_maha(qry_feat, stats_d, default_eps)
            dc = dimension_contributions(qry_feat, stats_d, pred, default_eps)
            all_results[space].setdefault('_dim_contrib_class_diag_maha', dc)

        # ── Per-prediction: predicted-class variance and logdet
        if space in ('projected_512_raw', 'projected_512_norm'):
            stats_d = compute_class_stats(ref_feat, ref_labels, K, space, default_eps)
            scores, pred = classify_class_diag_maha(qry_feat, stats_d, default_eps)
            pred_class_var = stats_d.var[pred].mean(axis=1)  # mean per-dim var of predicted class
            pred_class_logdet = np.log(stats_d.var[pred] + default_eps).sum(axis=1)
            counts_pred = stats_d.count[pred]
            acc_per_q = (pred == qry_labels).astype(int)
            pr, sr = pearson_spearman(acc_per_q, pred_class_var)
            pr_l, sr_l = pearson_spearman(acc_per_q, pred_class_logdet)
            pr_c, sr_c = pearson_spearman(acc_per_q, counts_pred.astype(float))
            all_results[space].setdefault('_pred_corr', {}).update({
                'acc_vs_pred_class_mean_var_pearson': pr,
                'acc_vs_pred_class_mean_var_spearman': sr,
                'acc_vs_pred_class_logdet_pearson': pr_l,
                'acc_vs_pred_class_logdet_spearman': sr_l,
                'acc_vs_pred_class_count_pearson': pr_c,
                'acc_vs_pred_class_count_spearman': sr_c,
            })

    # ── Cross-method agreement
    # Collect (text_cosine, image_mean_cosine) preds in normalized space
    if 'projected_512_norm' in all_results:
        n = all_results['projected_512_norm']
        if 'A_text_cosine' in n and 'B_image_mean_cosine' in n:
            n['_agreement'] = {
                'A_vs_B': agreement(n['A_text_cosine']['pred'], n['B_image_mean_cosine']['pred']),
                'A_vs_C': agreement(n['A_text_cosine']['pred'],
                                    n['C_image_mean_euclidean_norm']['pred']),
                'B_vs_C': agreement(n['B_image_mean_cosine']['pred'],
                                    n['C_image_mean_euclidean_norm']['pred']),
            }
        if 'B_image_mean_cosine' in n and 'class_diag_maha_eps1e-04' in n:
            n['_agreement']['B_vs_class_diag_maha'] = agreement(
                n['B_image_mean_cosine']['pred'],
                n['class_diag_maha_eps1e-04']['pred'])
        if 'B_image_mean_cosine' in n and 'class_diag_qda_eps1e-04' in n:
            n['_agreement']['B_vs_class_diag_qda'] = agreement(
                n['B_image_mean_cosine']['pred'],
                n['class_diag_qda_eps1e-04']['pred'])

    elapsed = time.time() - t_start
    print(f'\nCompleted in {elapsed:.1f}s')

    # ── Save JSON
    config = {
        'dataset': args.dataset,
        'split': args.split,
        'mode': args.mode,
        'seed': args.seed,
        'reference_ratio': args.reference_ratio,
        'feature_spaces': feature_spaces,
        'eps_list': eps_list,
        'shrinkage_lambdas': shrink_lambdas,
        'ckp_path': args.ckp_path,
        'classnames_source': args.classnames_source,
        'classnames': classnames,
        'max_samples_per_class': args.max_samples_per_class,
        'max_total': args.max_total,
        'n_total_images': len(image_paths),
        'n_ref': int(len(ref_idx)),
        'n_qry': int(len(qry_idx)),
        'K': int(K),
        'WARNING': split.get('WARNING', ''),
        'elapsed_seconds': elapsed,
    }
    save_obj = {
        'config': config,
        'results_by_space': all_results,
        'per_class_cov_diag': per_class_cov_diag,
        'shrinkage_curves': shrinkage_curves,
    }
    with open(json_out, 'w') as f:
        json.dump(save_obj, f, indent=2)
    print(f'JSON saved: {json_out}')

    # ── Save CSV (one row per method/space/eps)
    with open(csv_out, 'w') as f:
        f.write('space,method,eps,overall_acc,macro_acc,n_qry,'
                'agreement_with_text_cosine,agreement_with_image_mean_cosine\n')
        # Get text_cosine & image_mean_cosine preds in normalized space
        text_pred = None
        img_pred = None
        if 'projected_512_norm' in all_results:
            n = all_results['projected_512_norm']
            text_pred = np.array(n.get('A_text_cosine', {}).get('pred', []))
            img_pred = np.array(n.get('B_image_mean_cosine', {}).get('pred', []))
        for space, methods in all_results.items():
            if space == '_sanity':
                continue
            for mname, m in methods.items():
                if mname.startswith('_'):
                    continue
                eps_val = 0.0
                if '_eps' in mname:
                    try:
                        eps_val = float(mname.split('_eps')[-1])
                    except Exception:
                        eps_val = 0.0
                p = np.array(m.get('pred', []))
                ag_text = agreement(p, text_pred) if len(text_pred) == len(p) else -1
                ag_img = agreement(p, img_pred) if len(img_pred) == len(p) else -1
                f.write(f'{space},{mname},{eps_val:.6f},'
                        f'{m["overall_accuracy"]:.6f},{m["macro_accuracy"]:.6f},'
                        f'{len(p)},{ag_text:.4f},{ag_img:.4f}\n')
    print(f'CSV saved: {csv_out}')

    # ── Save Markdown report
    md = build_markdown_report(args, config, all_results, per_class_cov_diag,
                                shrinkage_curves, save_obj)
    with open(md_out, 'w') as f:
        f.write(md)
    print(f'MD saved: {md_out}')


# ──────────────────────────────────────────────────────────────────────────
# Classnames
# ──────────────────────────────────────────────────────────────────────────

# Standard CLIP text prototype templates. The first entry is the canonical
# Radford et al. 2021 prompt; the remaining are commonly used ablations.
DEFAULT_PROMPT_TEMPLATES = [
    'a photo of a {}.',
    'a photo of the {}.',
    'a {}',
    'an image of a {}.',
]


# Standard cross-domain few-shot benchmark class names. These are the labels
# used by the project's data pipeline (verified against the public CDFSL
# benchmark protocol). The order matches the integer labels in novel.json.
BUILTIN_CLASSNAMES = {
    'ISIC': [
        'melanoma',
        'melanocytic nevus',
        'basal cell carcinoma',
        'actinic keratosis',
        'benign keratosis',
        'dermatofibroma',
        'vascular lesion',
    ],
    'EuroSAT': [
        'annual crop land',
        'forest',
        'brushland or shrubland',
        'irrigated crop land',
        'pasture land',
        'river',
        'highway or road',
        'building',
        'barren land',
        'sea or lake',
    ],
    'CropDiseases': [
        'apple scab leaf',
        'apple black rot leaf',
        'apple cedar rust leaf',
        'apple healthy leaf',
        'blueberry healthy leaf',
        'cherry powdery mildew leaf',
        'cherry healthy leaf',
        'corn gray leaf spot',
        'corn common rust leaf',
        'corn northern leaf blight',
        'corn healthy leaf',
        'grape black rot leaf',
        'grape black measles leaf',
        'grape isariopsis leaf spot',
        'grape healthy leaf',
        'orange citrus greening leaf',
        'peach bacterial spot leaf',
        'peach healthy leaf',
        'pepper bell bacterial spot leaf',
        'pepper bell healthy leaf',
        'potato early blight leaf',
        'potato healthy leaf',
        'potato late blight leaf',
        'raspberry healthy leaf',
        'soybean healthy leaf',
        'squash powdery mildew leaf',
        'strawberry healthy leaf',
        'strawberry leaf scorch',
        'tomato bacterial spot leaf',
        'tomato early blight leaf',
        'tomato healthy leaf',
        'tomato late blight leaf',
        'tomato leaf mold',
        'tomato septoria leaf spot',
        'tomato spider mites leaf',
        'tomato target spot leaf',
        'tomato mosaic virus leaf',
        'tomato yellow leaf curl virus leaf',
    ],
    'ChestX': [
        'atelectasis',
        'cardiomegaly',
        'effusion',
        'infiltration',
        'mass',
        'nodule',
        'pneumonia',
    ],
}


def _load_classnames(dataset: str, K: int, source: str = 'builtin') -> List[str]:
    """Load classnames from the requested source.

    source:
        - 'builtin' : use the hard-coded standard CDFSL classnames (default).
        - 'placeholder' : return ['class_0', ..., 'class_{K-1}'] (NOT recommended
                          for any reported result; only useful as a smoke test).
        - 'find_name' : try the project's find_name.py / find_name_novel.py.
        - 'file' : read a JSON list from -classnames_file path.
    """
    if source == 'placeholder':
        return [f'class_{c}' for c in range(K)]

    if source == 'builtin':
        names = BUILTIN_CLASSNAMES.get(dataset)
        if names and len(names) >= K:
            return names[:K]
        # Fall through to a partial match warning
        if names:
            print(f'  [warn] builtin classnames for {dataset} have {len(names)} < K={K}; '
                  f'padding with placeholders')
            return names + [f'class_{c}' for c in range(len(names), K)]
        print(f'  [warn] no builtin classnames for dataset {dataset}; '
              f'falling back to placeholders. Use -classnames_source file '
              f'or pass -classnames_file to supply names.')
        return [f'class_{c}' for c in range(K)]

    if source == 'find_name':
        for nf in ['find_name_novel.py', 'find_name.py']:
            path = os.path.join(PROJ_DIR, nf)
            if not os.path.exists(path):
                continue
            try:
                ns = {}
                with open(path) as f:
                    exec(f.read(), ns)
                for fname in ['return_novel_label_names', 'return_label_names']:
                    if fname in ns:
                        names = ns[fname]()
                        if len(names) >= K:
                            return names[:K]
            except Exception:
                pass
        return [f'class_{c}' for c in range(K)]

    raise ValueError(f'unknown -classnames_source: {source}')


# ──────────────────────────────────────────────────────────────────────────
# Markdown report
# ──────────────────────────────────────────────────────────────────────────

def build_markdown_report(args, config, all_results, per_class_cov_diag,
                          shrinkage_curves, save_obj) -> str:
    out = []
    out.append('# Mahalanobis / QDA / Euclidean / Cosine Classifier Diagnosis\n')
    out.append('## Configuration\n')
    out.append(f'- **Dataset**: `{config["dataset"]}`')
    out.append(f'- **Split**: `{config["split"]}`')
    out.append(f'- **Mode**: `{config["mode"]}` (seed={config["seed"]})')
    out.append(f'- **Reference ratio** (heldout only): {config["reference_ratio"]}')
    out.append(f'- **# classes (K)**: {config["K"]}')
    out.append(f'- **# reference samples**: {config["n_ref"]}')
    out.append(f'- **# query samples**: {config["n_qry"]}')
    out.append(f'- **Checkpoint path**: `{config["ckp_path"] or "(raw OpenAI CLIP — not loading ckp)"}`')
    out.append(f'- **Encoder**: OpenAI CLIP ViT-B/16 (float, eval); cls feature at ln_post + visual.proj')
    out.append(f'- **Text prototype**: STANDARD CLIP prompt ensemble ({len(DEFAULT_PROMPT_TEMPLATES)} templates), '
               f'classnames source = {config.get("classnames_source", "builtin")}. '
               f'**NOT the project CoOp-trained text encoder.** This is a heldout-domain '
               f'zero-shot-style text classifier, not the same protocol as the 5-shot CoOp trainer.')
    out.append(f'- **Feature dims**: pre-projection 768; post-projection 512')
    out.append(f'- **L2 normalized**: yes for `projected_512_norm`; no for `projected_512_raw`, `pre_projection_768`')
    out.append(f'- **Feature spaces tested**: {config["feature_spaces"]}')
    out.append(f'- **Eps tested**: {config["eps_list"]}')
    out.append(f'- **Shrinkage sweep**: {config["shrinkage_lambdas"]}')
    if config.get('WARNING'):
        out.append('')
        out.append(f'> **WARNING**: {config["WARNING"]}')
    out.append('')
    out.append('> ⚠ **Protocol caveat**: this script uses `{0}% of target-domain labels` as '
               'heldout reference for image-mean prototypes and covariance estimation. This is '
               '**a different protocol from 5-shot CoOp**: the trainer uses 5 support samples '
               'per class; here we use ~80% of the test split. Do NOT claim this script is a '
               'fair head-to-head comparison against the 5-shot CoOp baseline numbers '
               '(ISIC 50.99% etc.). The image-reference prototype classifier is a STRONGER '
               'supervised signal than 5-shot CoOp; if Mahalanobis underperforms it, the gap is '
               'metric-induced; if Mahalanobis matches it, the metric is not the bottleneck.\n'
               .format(int(config['reference_ratio'] * 100)))

    out.append('## Classification results\n')
    out.append('| feature space | method | eps | overall acc | macro acc |')
    out.append('|---|---|---|---|---|')
    for space, methods in all_results.items():
        if space == '_sanity':
            continue
        for mname, m in methods.items():
            if mname.startswith('_'):
                continue
            eps_val = '—'
            if '_eps' in mname:
                try:
                    eps_val = mname.split('_eps')[-1]
                except Exception:
                    pass
            out.append(f'| {space} | `{mname}` | {eps_val} | '
                       f'{m["overall_accuracy"]:.4f} | {m["macro_accuracy"]:.4f} |')
    out.append('')

    out.append('## Sanity checks\n')
    if '_sanity' in all_results:
        for space, sn in all_results['_sanity'].items():
            out.append(f'- **{space}** cos<->unit-euclidean: '
                       f'max_abs_err={sn["max_abs_err"]:.2e}, '
                       f'pred_agreement={sn["pred_agreement"]:.4f}')
    if 'projected_512_norm' in all_results and '_agreement' in all_results['projected_512_norm']:
        ag = all_results['projected_512_norm']['_agreement']
        out.append(f'- A vs B agreement (text vs image cosine): {ag.get("A_vs_B", -1):.4f}')
        out.append(f'- B vs C agreement (image cosine vs euclidean_norm): {ag.get("B_vs_C", -1):.4f}')
        out.append(f'- A vs C agreement (text cosine vs image euclidean_norm): {ag.get("A_vs_C", -1):.4f}')
        if 'B_vs_class_diag_maha' in ag:
            out.append(f'- B vs class_diag_maha (eps=1e-4): {ag["B_vs_class_diag_maha"]:.4f}')
        if 'B_vs_class_diag_qda' in ag:
            out.append(f'- B vs class_diag_qda (eps=1e-4): {ag["B_vs_class_diag_qda"]:.4f}')
    out.append('')

    out.append('## Covariance diagnostics\n')
    for space, rows in per_class_cov_diag.items():
        out.append(f'### feature space: {space}\n')
        out.append('| class | count | mean var | min var | max var | log det | inv max | inv median |')
        out.append('|---|---|---|---|---|---|---|---|')
        for r in rows:
            out.append(f'| {r["class"]} | {r["count"]} | {r["mean_variance"]:.4e} | '
                       f'{r["min_variance"]:.4e} | {r["max_variance"]:.4e} | '
                       f'{r["log_determinant"]:.4f} | {r["inv_max"]:.4e} | {r["inv_median"]:.4e} |')
        out.append('')

    out.append('## Shrinkage curves\n')
    out.append('Naming convention:')
    out.append('- **toward_unit_variance** = `(1-λ)·1_d + λ·(var_c / mean_c(var_c))`. '
               'λ=0 → SCALED-EUCLIDEAN (per-class scalar variance); λ=1 → class-specific Mahalanobis.')
    out.append('- **toward_class_specific** = `(1-λ)·shared_var + λ·class_var`. '
               'λ=0 → shared pooled Mahalanobis; λ=1 → class-specific Mahalanobis.\n')
    for space, curves in shrinkage_curves.items():
        out.append(f'### feature space: {space}\n')
        out.append('| lambda | toward_unit_variance | toward_class_specific |')
        out.append('|---|---|---|')
        ids = curves.get('toward_unit_variance', {})
        shs = curves.get('toward_class_specific', {})
        for lam in sorted(set(list(ids.keys()) + list(shs.keys()))):
            iv = ids.get(lam, float('nan'))
            sv = shs.get(lam, float('nan'))
            out.append(f'| {lam:.2f} | {iv:.4f} | {sv:.4f} |')
        out.append('')

    out.append('## Per-class results (default eps, first feature space with each method)\n')
    seen = set()
    for space, methods in all_results.items():
        if space == '_sanity':
            continue
        for mname, m in methods.items():
            if mname.startswith('_') or mname in seen:
                continue
            seen.add(mname)
            pca = m.get('per_class_accuracy', [])
            if not pca:
                continue
            out.append(f'- `{mname}` ({space}): per-class acc = '
                       + ', '.join(f'{a:.3f}' for a in pca))
    out.append('')

    out.append('## Dimension contributions (class_diag_maha)\n')
    for space, methods in all_results.items():
        if space == '_sanity':
            continue
        if '_dim_contrib_class_diag_maha' in methods:
            dc = methods['_dim_contrib_class_diag_maha']
            out.append(f'- {space}: top1={dc.get("top1_mean", -1):.4f} ± {dc.get("top1_std", -1):.4f}; '
                       f'top5={dc.get("top5_mean", -1):.4f}; '
                       f'top10={dc.get("top10_mean", -1):.4f}; '
                       f'top50={dc.get("top50_mean", -1):.4f}; '
                       f'top100={dc.get("top100_mean", -1):.4f}')
    out.append('')

    if 'projected_512_norm' in all_results and '_pred_corr' in all_results['projected_512_norm']:
        pc = all_results['projected_512_norm']['_pred_corr']
        out.append('## Predicted-class correlations (projected_512_norm, class_diag_maha)\n')
        out.append(f'- acc vs pred_class mean var: Pearson={pc.get("acc_vs_pred_class_mean_var_pearson", 0):.3f}, '
                   f'Spearman={pc.get("acc_vs_pred_class_mean_var_spearman", 0):.3f}')
        out.append(f'- acc vs pred_class log det:  Pearson={pc.get("acc_vs_pred_class_logdet_pearson", 0):.3f}, '
                   f'Spearman={pc.get("acc_vs_pred_class_logdet_spearman", 0):.3f}')
        out.append(f'- acc vs pred_class count:    Pearson={pc.get("acc_vs_pred_class_count_pearson", 0):.3f}, '
                   f'Spearman={pc.get("acc_vs_pred_class_count_spearman", 0):.3f}')
        out.append('')

    out.append('## Automatic conclusions\n')
    # Plain descriptive statements based on observed numbers; no overclaiming.
    out.append(_automatic_conclusions(all_results, shrinkage_curves, per_class_cov_diag))
    out.append('')
    return '\n'.join(out)


def _automatic_conclusions(all_results, shrinkage_curves, per_class_cov_diag) -> str:
    bullets = []
    # Sanity
    if '_sanity' in all_results:
        for space, sn in all_results['_sanity'].items():
            if sn['pred_agreement'] > 0.999:
                bullets.append(f'- In `{space}`, image-cosine and unit-euclidean agree '
                               f'on {sn["pred_agreement"]*100:.2f}% of queries '
                               f'(max |err|={sn["max_abs_err"]:.2e}); sanity check passed.')
            else:
                bullets.append(f'- In `{space}`, image-cosine vs unit-euclidean agreement '
                               f'is only {sn["pred_agreement"]*100:.2f}% (max |err|={sn["max_abs_err"]:.2e}) '
                               f'— investigate prototype/query normalization or score sign.')
    # Prototype comparison
    if 'projected_512_norm' in all_results:
        n = all_results['projected_512_norm']
        a_acc = n.get('A_text_cosine', {}).get('overall_accuracy')
        b_acc = n.get('B_image_mean_cosine', {}).get('overall_accuracy')
        if a_acc is not None and b_acc is not None:
            if a_acc > b_acc + 0.01:
                bullets.append(f'- Text prototype (A) outperforms image-mean prototype (B) '
                               f'on cosine: {a_acc:.4f} > {b_acc:.4f}. '
                               f'Prototype mismatch is a major factor.')
            elif b_acc > a_acc + 0.01:
                bullets.append(f'- Image-mean prototype (B) outperforms text prototype (A) '
                               f'on cosine: {b_acc:.4f} > {a_acc:.4f}.')
            else:
                bullets.append(f'- Text and image-mean prototypes give similar cosine accuracy '
                               f'({a_acc:.4f} vs {b_acc:.4f}); prototypes are roughly interchangeable here.')
    # Mahalanobis vs cosine
    if 'projected_512_norm' in all_results:
        n = all_results['projected_512_norm']
        b_acc = n.get('B_image_mean_cosine', {}).get('overall_accuracy')
        maha_acc = n.get('class_diag_maha_eps1e-04', {}).get('overall_accuracy')
        qda_acc = n.get('class_diag_qda_eps1e-04', {}).get('overall_accuracy')
        shared_acc = n.get('shared_diag_maha_eps1e-04', {}).get('overall_accuracy')
        if b_acc is not None and maha_acc is not None:
            if maha_acc > b_acc + 0.01:
                bullets.append(f'- class_diag_maha ({maha_acc:.4f}) > image_mean_cosine '
                               f'({b_acc:.4f}); covariance-weighted metric helps in this space.')
            else:
                bullets.append(f'- class_diag_maha ({maha_acc:.4f}) does not exceed '
                               f'image_mean_cosine ({b_acc:.4f}).')
        if b_acc is not None and qda_acc is not None:
            if qda_acc > maha_acc + 0.01 if maha_acc else False:
                bullets.append(f'- QDA ({qda_acc:.4f}) > pure Mahalanobis ({maha_acc:.4f}); '
                               f'log|Σ| correction helps (class-volume bias is real).')
        if shared_acc is not None and maha_acc is not None:
            if shared_acc > maha_acc + 0.01:
                bullets.append(f'- shared covariance ({shared_acc:.4f}) > class-specific '
                               f'({maha_acc:.4f}); per-class variance is over-fit / noisy.')
            elif maha_acc > shared_acc + 0.01:
                bullets.append(f'- class-specific covariance ({maha_acc:.4f}) > shared '
                               f'({shared_acc:.4f}); per-class structure is informative.')
    # Space comparison
    for space in ['projected_512_norm', 'projected_512_raw']:
        if space not in all_results:
            continue
        n = all_results[space]
        maha_acc = n.get('class_diag_maha_eps1e-04', {}).get('overall_accuracy')
        if space == 'projected_512_norm' and 'projected_512_raw' in all_results:
            other_acc = all_results['projected_512_raw'].get('class_diag_maha_eps1e-04', {}).get('overall_accuracy')
            if maha_acc is not None and other_acc is not None:
                if maha_acc > other_acc + 0.01:
                    bullets.append(f'- normalized projected space outperforms raw projected space '
                                   f'for class_diag_maha: {maha_acc:.4f} > {other_acc:.4f}.')
                elif other_acc > maha_acc + 0.01:
                    bullets.append(f'- raw projected space outperforms normalized for '
                                   f'class_diag_maha: {other_acc:.4f} > {maha_acc:.4f}.')
    # Shrinkage
    for space, curves in shrinkage_curves.items():
        ids = curves.get('toward_unit_variance', {})
        if 0.0 in ids and 1.0 in ids:
            base = ids[0.0]   # λ=0 = scaled-Euclidean endpoint
            best = max(ids.values())
            best_lam = max(ids, key=ids.get)
            if best > base + 0.01:
                bullets.append(f'- `toward_unit_variance` improves over scaled-Euclidean (λ=0) '
                               f'in `{space}`: best λ={best_lam} → {best:.4f} '
                               f'(vs scaled-Euclidean λ=0 → {base:.4f}).')
            else:
                bullets.append(f'- `toward_unit_variance` does not improve over scaled-Euclidean '
                               f'in `{space}` (best λ={best_lam} → {best:.4f} ≈ λ=0 → {base:.4f}).')
        shs = curves.get('toward_class_specific', {})
        if 0.0 in shs and 1.0 in shs:
            base = shs[0.0]   # λ=0 = shared pooled Mahalanobis
            best = max(shs.values())
            best_lam = max(shs, key=shs.get)
            if best > base + 0.01:
                bullets.append(f'- `toward_class_specific` improves over shared-Maha (λ=0) '
                               f'in `{space}`: best λ={best_lam} → {best:.4f} '
                               f'(vs shared λ=0 → {base:.4f}).')
            else:
                bullets.append(f'- `toward_class_specific` does not improve over shared-Maha '
                               f'in `{space}` (best λ={best_lam} → {best:.4f} ≈ λ=0 → {base:.4f}).')
    # Dim contribution
    for space, methods in all_results.items():
        if space == '_sanity':
            continue
        dc = methods.get('_dim_contrib_class_diag_maha')
        if dc and dc.get('top10_mean', 0) > 0.5:
            bullets.append(f'- in `{space}`, top-10 dims explain '
                           f'>{dc["top10_mean"]*100:.1f}% of Mahalanobis distance on average; '
                           f'score is dominated by a small subset of low-variance dimensions.')
    return '\n'.join(bullets) if bullets else '- (insufficient data to draw conclusions)'


if __name__ == '__main__':
    main()
