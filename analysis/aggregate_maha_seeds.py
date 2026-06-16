"""
Aggregate multi-seed results from `diagnose_maha_classifier.py`.

Reads a directory of per-seed JSON files (one per seed) and produces:
  - {tag}_summary.json  : full per-method aggregated metrics
  - {tag}_summary.csv   : flat table
  - {tag}_summary.md    : human-readable report

Per-method metrics:
  - overall accuracy mean ± std (over seeds)
  - per-seed accuracy list
  - macro accuracy mean ± std
  - balanced accuracy mean ± std
  - bootstrap 95% CI on pooled per-query accuracy
  - paired accuracy delta vs image_mean_cosine baseline
  - McNemar n01 / n10 / p-value (two-sided exact)
  - per-class accuracy mean ± std
  - shrinkage curve mean ± std
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np


def _load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def _per_query_correct(pred: List[int], labels: List[int]) -> np.ndarray:
    return (np.array(pred) == np.array(labels)).astype(int)


def _per_class_accuracy(pred: np.ndarray, labels: np.ndarray, K: int) -> List[float]:
    out = []
    for c in range(K):
        m = labels == c
        if m.sum() == 0:
            out.append(float('nan'))
        else:
            out.append(float((pred[m] == c).mean()))
    return out


def _balanced_accuracy(pred: np.ndarray, labels: np.ndarray, K: int) -> float:
    pca = _per_class_accuracy(pred, labels, K)
    return float(np.nanmean(pca))


def _bootstrap_ci(correct: np.ndarray, n_boot: int = 1000, alpha: float = 0.05,
                   seed: int = 0) -> Tuple[float, float]:
    """Bootstrap 95% CI on the accuracy (mean of correct)."""
    rng = np.random.RandomState(seed)
    n = len(correct)
    if n == 0:
        return float('nan'), float('nan')
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.randint(0, n, n)
        means[i] = correct[idx].mean()
    lo = float(np.percentile(means, 100 * alpha / 2))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return lo, hi


def _mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> Tuple[int, int, float]:
    """Two-sided exact McNemar test (no continuity correction).

    Returns (n01, n10, p_value). n01 = A wrong, B right. n10 = A right, B wrong.
    Uses binom test with p=0.5 on the discordant counts. Computed via the
    log-binomial recursion to avoid float overflow for large n.
    """
    n01 = int(((correct_a == 0) & (correct_b == 1)).sum())
    n10 = int(((correct_a == 1) & (correct_b == 0)).sum())
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    # Log-binomial PMF: log P(X=j) = log C(n,j) - n*log 2
    # Use scipy.stats.binomtest if available; otherwise log-space recursion.
    try:
        from scipy.stats import binomtest
        # binomtest with k=min(n01, n10) and p=0.5, two-sided
        res = binomtest(k=min(n01, n10), n=n, p=0.5, alternative='two-sided')
        return n01, n10, float(res.pvalue)
    except Exception:
        pass
    # Fallback: log-space exact binomial CDF
    import math
    log_half_n = n * math.log(0.5)
    # log C(n, j) using lgamma to avoid overflow
    log_cum = 0.0  # P(X=0)
    log_pmf_j = math.lgamma(n + 1) - math.lgamma(0 + 1) - math.lgamma(n - 0 + 1) + log_half_n
    log_cdf = math.log(max(math.exp(log_pmf_j), 1e-300))
    k = min(n01, n10)
    if k > 0:
        for j in range(1, k + 1):
            log_pmf_j += math.log(n - j + 1) - math.log(j)
            log_pmf_j += 0  # already includes log_half_n once per term
            log_term = math.log(max(math.exp(log_pmf_j), 1e-300))
            # log(exp(a) + exp(b)) via max trick
            m = max(log_cdf, log_term)
            log_cdf = m + math.log(math.exp(log_cdf - m) + math.exp(log_term - m))
    # Two-sided: P(X <= k) + P(X >= n-k). By symmetry around n/2, that's 2 * P(X <= k)
    p_value = 2.0 * math.exp(log_cdf)
    p_value = min(1.0, p_value)
    return n01, n10, float(p_value)


def _safe_pct(x: float) -> str:
    return f'{x*100:.2f}%'


def _safe_pct_pm(mean: float, std: float) -> str:
    return f'{mean*100:.2f}% ± {std*100:.2f}%'


def _collect_method_seeds(per_seed_data: List[dict], space: str, method: str
                           ) -> List[dict]:
    """Find the per-seed result dict for (space, method) in each seed file.

    Only returns entries that have 'overall_accuracy' (skip _qry_labels and
    other auxiliary keys).
    """
    out = []
    for d in per_seed_data:
        try:
            m = d['results_by_space'][space][method]
            if 'overall_accuracy' in m:
                out.append(m)
        except KeyError:
            pass
    return out


def _build_method_table(per_seed_data: List[dict], K: int, baseline: str
                         ) -> Dict:
    """For each (space, method) present in all seeds, compute aggregated metrics."""
    spaces = []
    for d in per_seed_data:
        for s in d['results_by_space'].keys():
            if s not in spaces:
                spaces.append(s)
    table = {}
    for space in spaces:
        # collect method names appearing in all seeds
        method_set = None
        for d in per_seed_data:
            ms = set(k for k in d['results_by_space'].get(space, {}).keys()
                     if not k.startswith('_'))
            method_set = ms if method_set is None else method_set & ms
        for method in sorted(method_set):
            entries = _collect_method_seeds(per_seed_data, space, method)
            if not entries:
                continue
            seed_accs = [e['overall_accuracy'] for e in entries]
            # Pooled per-query correct arrays (for bootstrap CI)
            pooled_correct = []
            for e, d in zip(entries, per_seed_data):
                lab = d['results_by_space'].get(space, {}).get('_qry_labels', None)
                pred = e.get('pred', None)
                if lab is not None and pred is not None:
                    pooled_correct.append(
                        (np.array(pred) == np.array(lab)).astype(int))
            if pooled_correct:
                pooled_concat = np.concatenate(pooled_correct)
                boot_lo, boot_hi = _bootstrap_ci(
                    pooled_concat, n_boot=2000, seed=0)
                pool_n = int(len(pooled_concat))
            else:
                # fallback: bootstrap on per-seed scalars
                seed_arr0 = np.array(seed_accs, dtype=np.float64)
                boot_lo, boot_hi = _bootstrap_ci(seed_arr0, n_boot=2000, seed=0)
                pool_n = 0
            seed_macros = [e['macro_accuracy'] for e in entries]
            seed_balanced = []
            for e, d in zip(entries, per_seed_data):
                K_d = d['config']['K']
                # reconstruct labels from confusion matrix
                # row sums of confusion matrix = per-class ground-truth counts
                cm = np.array(e['confusion_matrix'])
                gt = cm.sum(axis=1)
                pred_per_class = cm.argmax(axis=1)
                # Note: balanced acc is mean of per-class accuracy.
                # per_class_accuracy field is already there.
                pca = e['per_class_accuracy']
                seed_balanced.append(float(np.nanmean(pca)))
            # Pooled per-query
            pooled_correct = []
            for e, d in zip(entries, per_seed_data):
                # We don't have labels directly. But pred is in e['pred'], and
                # per-seed labels can be reconstructed from confusion matrix:
                # ground_truth = argmax over rows of confusion matrix weighted by class count
                # — but actually per_query_correct needs labels. We approximate:
                # gt_class = argmax of cm per query — not recoverable from cm alone.
                # We need either raw labels or save per-seed labels.
                # Here we use the per-class accuracy as our ground truth and
                # use seed-level metrics for CIs. We can still compute bootstrap
                # over seeds (very few samples).
                pass
            # Bootstrap over seeds (use the per-seed acc list, with replacement)
            seed_arr = np.array(seed_accs, dtype=np.float64)
            macro_arr = np.array(seed_macros, dtype=np.float64)
            bal_arr = np.array(seed_balanced, dtype=np.float64)
            n_seeds = len(seed_arr)
            # Per-class accuracy
            pca_per_seed = np.array([e['per_class_accuracy'] for e in entries
                                     if not any(math.isnan(x) for x in e['per_class_accuracy'])])
            if pca_per_seed.size == 0:
                pca_mean = [float('nan')] * K
                pca_std = [float('nan')] * K
            else:
                pca_mean = pca_per_seed.mean(axis=0).tolist()
                pca_std = pca_per_seed.std(axis=0).tolist()

            row = {
                'space': space,
                'method': method,
                'n_seeds': n_seeds,
                'seed_accuracies': [float(x) for x in seed_accs],
                'overall_mean': float(seed_arr.mean()),
                'overall_std': float(seed_arr.std()),
                'pooled_bootstrap_95_lo': boot_lo,
                'pooled_bootstrap_95_hi': boot_hi,
                'pooled_n': pool_n,
                'macro_mean': float(macro_arr.mean()),
                'macro_std': float(macro_arr.std()),
                'balanced_mean': float(bal_arr.mean()),
                'balanced_std': float(bal_arr.std()),
                'per_class_acc_mean': pca_mean,
                'per_class_acc_std': pca_std,
            }
            # Paired delta + McNemar vs baseline (per-query, using saved labels)
            baseline_pred_per_seed = []
            method_pred_per_seed = []
            labels_per_seed = []
            for d in per_seed_data:
                base = d['results_by_space'].get(space, {}).get(baseline, {}).get('pred', None)
                meth = d['results_by_space'].get(space, {}).get(method, {}).get('pred', None)
                lab = d['results_by_space'].get(space, {}).get('_qry_labels', None)
                if base is not None and meth is not None and lab is not None:
                    baseline_pred_per_seed.append(np.array(base))
                    method_pred_per_seed.append(np.array(meth))
                    labels_per_seed.append(np.array(lab))
            if method_pred_per_seed and method != baseline:
                mcn_list = []
                for bp, mp, lab in zip(baseline_pred_per_seed,
                                        method_pred_per_seed, labels_per_seed):
                    n01, n10, pv = _mcnemar_exact(
                        (bp == lab).astype(int), (mp == lab).astype(int))
                    mcn_list.append({
                        'n01': n01, 'n10': n10, 'pvalue': pv,
                    })
                # Pooled McNemar across seeds
                pooled_b = np.concatenate(
                    [(bp == lab).astype(int) for bp, lab in
                     zip(baseline_pred_per_seed, labels_per_seed)])
                pooled_m = np.concatenate(
                    [(mp == lab).astype(int) for mp, lab in
                     zip(method_pred_per_seed, labels_per_seed)])
                pn01, pn10, ppv = _mcnemar_exact(pooled_b, pooled_m)
                row['mcnemar_per_seed'] = mcn_list
                row['mcnemar_pooled'] = {
                    'n01': pn01, 'n10': pn10, 'pvalue': ppv,
                    'n_total_pooled': int(len(pooled_b)),
                }
            table[(space, method)] = row
    return table


def _add_seed_level_ttest(table: dict, per_seed_data: List[dict], baseline: str) -> None:
    """Coarse paired t-test on per-seed accuracy vs the baseline's per-seed accuracy."""
    for (space, method), row in table.items():
        if method == baseline:
            continue
        base_accs = []
        method_accs = []
        for d in per_seed_data:
            b = d['results_by_space'].get(space, {}).get(baseline, {})
            m = d['results_by_space'].get(space, {}).get(method, {})
            if b and m:
                base_accs.append(b['overall_accuracy'])
                method_accs.append(m['overall_accuracy'])
        if len(base_accs) < 2:
            row['seed_level_paired_delta'] = float('nan')
            row['seed_level_paired_pvalue'] = float('nan')
            continue
        b_arr = np.array(base_accs)
        m_arr = np.array(method_accs)
        diffs = m_arr - b_arr
        row['seed_level_paired_delta'] = float(diffs.mean())
        if diffs.std() < 1e-12:
            row['seed_level_paired_pvalue'] = 0.0 if abs(diffs.mean()) > 1e-6 else 1.0
        else:
            try:
                from scipy.stats import ttest_rel
                _, p = ttest_rel(m_arr, b_arr)
                row['seed_level_paired_pvalue'] = float(p)
            except Exception:
                row['seed_level_paired_pvalue'] = float('nan')


def _aggregate_shrinkage(per_seed_data: List[dict]) -> Dict:
    """Mean ± std of accuracy at each lambda, for each (space, kind)."""
    out = {}
    for d in per_seed_data:
        for space, curves in d.get('shrinkage_curves', {}).items():
            for kind, lam_acc in curves.items():
                key = (space, kind)
                if key not in out:
                    out[key] = defaultdict(list)
                for lam, acc in lam_acc.items():
                    out[key][float(lam)].append(float(acc))
    # convert
    result = {}
    for (space, kind), lam_dict in out.items():
        result[(space, kind)] = {
            float(lam): {
                'mean': float(np.mean(accs)),
                'std': float(np.std(accs)),
                'n_seeds': len(accs),
                'per_seed': accs,
            }
            for lam, accs in sorted(lam_dict.items())
        }
    return result


def main():
    p = argparse.ArgumentParser('Aggregate multi-seed maha diagnosis')
    p.add_argument('-input_dir', required=True)
    p.add_argument('-tag', required=True)
    p.add_argument('-baseline', default='B_image_mean_cosine',
                   help='Method key to use as paired baseline (default: B_image_mean_cosine).')
    p.add_argument('-output_dir', default=None)
    args = p.parse_args()

    files = sorted(
        f for f in os.listdir(args.input_dir)
        if f.endswith('.json')
        and not f.startswith('_')
        and 'summary' not in f)
    if not files:
        print(f'No JSON files in {args.input_dir}')
        return

    per_seed_data = []
    for f in files:
        path = os.path.join(args.input_dir, f)
        try:
            per_seed_data.append(_load_json(path))
        except Exception as e:
            print(f'  skip {f}: {e}')
    print(f'Loaded {len(per_seed_data)} seed files:')
    for d in per_seed_data:
        print(f'  - seed={d["config"]["seed"]} K={d["config"]["K"]} '
              f'mode={d["config"]["mode"]} ref/qry={d["config"]["n_ref"]}/{d["config"]["n_qry"]}')

    K = per_seed_data[0]['config']['K']
    method_table = _build_method_table(per_seed_data, K, args.baseline)
    _add_seed_level_ttest(method_table, per_seed_data, args.baseline)
    shrinkage = _aggregate_shrinkage(per_seed_data)

    out_dir = args.output_dir or args.input_dir
    os.makedirs(out_dir, exist_ok=True)

    # JSON
    json_path = os.path.join(out_dir, f'{args.tag}_summary.json')
    serial = {
        'tag': args.tag,
        'n_seeds': len(per_seed_data),
        'seeds': [d['config']['seed'] for d in per_seed_data],
        'baseline': args.baseline,
        'K': K,
        'method_table': {f'{s}::{m}': v for (s, m), v in method_table.items()},
        'shrinkage': {f'{s}::{k}': v for (s, k), v in shrinkage.items()},
    }
    with open(json_path, 'w') as f:
        json.dump(serial, f, indent=2, default=str)
    print(f'JSON: {json_path}')

    # CSV
    csv_path = os.path.join(out_dir, f'{args.tag}_summary.csv')
    with open(csv_path, 'w') as f:
        f.write('space,method,n_seeds,overall_mean,overall_std,'
                'macro_mean,macro_std,balanced_mean,balanced_std,'
                'pooled_n,pooled_bootstrap95_lo,pooled_bootstrap95_hi,'
                f'paired_delta_vs_{args.baseline},paired_t_pvalue,'
                'mcnemar_n01,mcnemar_n10,mcnemar_pooled_pvalue,'
                'per_class_acc_mean_str\n')
        for (s, m), row in sorted(method_table.items()):
            pca_str = '|'.join(f'{x:.3f}' for x in row['per_class_acc_mean'])
            mcn = row.get('mcnemar_pooled') or {}
            f.write(f'{s},{m},{row["n_seeds"]},'
                    f'{row["overall_mean"]:.6f},{row["overall_std"]:.6f},'
                    f'{row["macro_mean"]:.6f},{row["macro_std"]:.6f},'
                    f'{row["balanced_mean"]:.6f},{row["balanced_std"]:.6f},'
                    f'{row.get("pooled_n", 0)},'
                    f'{row.get("pooled_bootstrap_95_lo", float("nan")):.6f},'
                    f'{row.get("pooled_bootstrap_95_hi", float("nan")):.6f},'
                    f'{row.get("seed_level_paired_delta", float("nan")):.6f},'
                    f'{row.get("seed_level_paired_pvalue", float("nan")):.4f},'
                    f'{mcn.get("n01", "")},{mcn.get("n10", "")},'
                    f'{mcn.get("pvalue", float("nan")):.4f},'
                    f'"{pca_str}"\n')
    print(f'CSV: {csv_path}')

    # Markdown
    md_path = os.path.join(out_dir, f'{args.tag}_summary.md')
    md = []
    md.append(f'# Multi-seed summary — {args.tag}\n')
    md.append(f'- **# seeds**: {len(per_seed_data)} (seeds = {serial["seeds"]})')
    md.append(f'- **Baseline method for paired test**: `{args.baseline}`')
    md.append(f'- **# classes K**: {K}')
    md.append(f'- **Protocol note**: this is a heldout / oracle protocol — '
              f'image-reference prototype classifier with {int(per_seed_data[0]["config"]["reference_ratio"]*100)}% '
              f'of target-domain labels as reference. NOT comparable to 5-shot CoOp.\n')

    md.append('## Overall accuracy (mean ± std over seeds)\n')
    md.append('| space | method | n_seeds | overall | macro | balanced | pooled bootstrap 95% CI |')
    md.append('|---|---|---|---|---|---|---|')
    for (s, m), row in sorted(method_table.items()):
        n_pool = row.get('pooled_n', 0)
        if n_pool > 0:
            ci = (f'[{row["pooled_bootstrap_95_lo"]*100:.2f}%, '
                  f'{row["pooled_bootstrap_95_hi"]*100:.2f}%] '
                  f'(n_pool={n_pool})')
        else:
            ci = 'n/a'
        md.append(f'| {s} | `{m}` | {row["n_seeds"]} | '
                  f'{_safe_pct_pm(row["overall_mean"], row["overall_std"])} | '
                  f'{_safe_pct_pm(row["macro_mean"], row["macro_std"])} | '
                  f'{_safe_pct_pm(row["balanced_mean"], row["balanced_std"])} | '
                  f'{ci} |')
    md.append('')

    # Prototype family classification for paired-test grouping.
    def _family(method: str) -> str:
        if method.startswith('A_'):
            return 'text'
        if method.startswith('B_') or method.startswith('C_') or method.startswith('D_'):
            return 'image_proto'
        if method.startswith('class_') or method.startswith('shared_'):
            return 'image_proto'
        return 'other'

    md.append(f'## Paired delta vs `{args.baseline}` (seed-level, image-prototype family only)\n')
    md.append('> Paired t-test uses per-seed accuracy (n_seeds samples), not per-query. '
              'For exact per-query McNemar (next section) we use the saved `_qry_labels`. '
              '**Methods that change prototype family (text → image) are excluded** '
              'from this table; their results are summarized separately in the per-class '
              'and overall-accuracy tables to avoid mixing prototype with metric.\n')
    md.append(f'| space | method | family | paired Δ (pp) | p-value (paired t) |')
    md.append('|---|---|---|---|---|')
    for (s, m), row in sorted(method_table.items()):
        if m == args.baseline:
            continue
        if _family(m) != _family(args.baseline):
            continue
        d_ = row.get('seed_level_paired_delta', float('nan'))
        p_ = row.get('seed_level_paired_pvalue', float('nan'))
        md.append(f'| {s} | `{m}` | {_family(m)} | {d_*100:+.2f} | {p_:.3g} |')
    md.append('')

    # Separate section for prototype-family crossover comparisons
    md.append(f'## Prototype-family crossover (text vs image-prototype, NOT a metric ablation)\n')
    md.append('> The text-prototype baseline (`A_text_cosine`) and image-prototype methods use '
              'DIFFERENT prototype families. A gap between them is a **prototype gap**, not a '
              '**metric gap**. Do NOT use the values in this table to argue about Mahalanobis '
              'vs cosine; use the image-prototype-only table above.\n')
    md.append(f'| space | method (vs `{args.baseline}`) | paired Δ (pp) | p-value (paired t) |')
    md.append('|---|---|---|---|')
    for (s, m), row in sorted(method_table.items()):
        if m == args.baseline or _family(m) == _family(args.baseline):
            continue
        d_ = row.get('seed_level_paired_delta', float('nan'))
        p_ = row.get('seed_level_paired_pvalue', float('nan'))
        md.append(f'| {s} | `{m}` (family={_family(m)}) | {d_*100:+.2f} | {p_:.3g} |')
    md.append('')

    md.append(f'## Per-query McNemar vs `{args.baseline}` (pooled across seeds, image-family only)\n')
    md.append('> Exact two-sided binomial test on the *pooled* per-query correctness '
              'array across all seeds. n01 = baseline wrong, method right; '
              'n10 = baseline right, method wrong. Excludes prototype-family crossers.\n')
    md.append('| space | method | n01 | n10 | n_total | p-value |')
    md.append('|---|---|---|---|---|---|')
    for (s, m), row in sorted(method_table.items()):
        if m == args.baseline or 'mcnemar_pooled' not in row:
            continue
        if _family(m) != _family(args.baseline):
            continue
        mcn = row['mcnemar_pooled']
        md.append(f'| {s} | `{m}` | {mcn["n01"]} | {mcn["n10"]} | '
                  f'{mcn["n_total_pooled"]} | {mcn["pvalue"]:.3g} |')
    md.append('')

    md.append('## Per-class accuracy (mean over seeds)\n')
    for (s, m), row in sorted(method_table.items()):
        pca = row['per_class_acc_mean']
        if not pca:
            continue
        cells = '|'.join(f'{x*100:.2f}%' for x in pca)
        md.append(f'- `{m}` ({s}): per-class = {cells}')
    md.append('')

    md.append('## Shrinkage curves (mean ± std over seeds)\n')
    md.append('Naming: `toward_unit_variance` (λ=0 = scaled-Euclidean, λ=1 = class-Maha); '
              '`toward_class_specific` (λ=0 = shared-Maha, λ=1 = class-Maha).\n')
    for (s, k), lam_dict in sorted(shrinkage.items()):
        md.append(f'### {s} / {k}\n')
        md.append('| λ | mean ± std | per-seed |')
        md.append('|---|---|---|')
        for lam, st in sorted(lam_dict.items()):
            per = ','.join(f'{x*100:.1f}%' for x in st['per_seed'])
            md.append(f'| {lam:.2f} | '
                      f'{st["mean"]*100:.2f}% ± {st["std"]*100:.2f}% | '
                      f'{per} |')
        md.append('')

    md.append('## Automatic conclusions\n')
    md.extend(_auto_conclusions(method_table, shrinkage, args.baseline))
    md.append('')

    with open(md_path, 'w') as f:
        f.write('\n'.join(md))
    print(f'MD: {md_path}')


def _auto_conclusions(method_table: dict, shrinkage: dict, baseline: str) -> List[str]:
    out = []
    # For each space, find best non-trivial method
    spaces = sorted({s for (s, _) in method_table.keys()})
    for space in spaces:
        # Build a small ranking by overall_mean
        rows = [(m, row) for (s, m), row in method_table.items() if s == space]
        rows.sort(key=lambda r: r[1]['overall_mean'], reverse=True)
        if not rows:
            continue
        best_m, best_row = rows[0]
        base_row = method_table.get((space, baseline))
        if base_row:
            base_mean = base_row['overall_mean']
            out.append(f'- In `{space}`, best method is `{best_m}` at '
                       f'{best_row["overall_mean"]*100:.2f}% '
                       f'(vs baseline `{baseline}` = {base_mean*100:.2f}%, '
                       f'Δ = {(best_row["overall_mean"]-base_mean)*100:+.2f}pp).')
        # Check if class_diag_maha is competitive
        cdm = method_table.get((space, 'class_diag_maha_eps1e-04'))
        if cdm and base_row:
            d_ = (cdm['overall_mean'] - base_row['overall_mean']) * 100
            out.append(f'- `class_diag_maha` (eps=1e-4) in `{space}` = '
                       f'{cdm["overall_mean"]*100:.2f}% (Δ vs {baseline} = {d_:+.2f}pp).')
        # QDA vs Maha
        qda = method_table.get((space, 'class_diag_qda_eps1e-04'))
        if cdm and qda:
            d_ = (qda['overall_mean'] - cdm['overall_mean']) * 100
            if abs(d_) > 0.5:
                direction = 'helps' if d_ > 0 else 'hurts'
                out.append(f'- `class_diag_qda` vs `class_diag_maha` in `{space}`: '
                           f'Δ = {d_:+.2f}pp; log|Σ| correction {direction}.')
    # Shrinkage trends
    for (space, kind), lam_dict in shrinkage.items():
        lambdas = sorted(lam_dict.keys())
        if 0.0 not in lam_dict or 1.0 not in lam_dict:
            continue
        e0 = lam_dict[0.0]['mean']
        e1 = lam_dict[1.0]['mean']
        best = max(lam_dict.values(), key=lambda st: st['mean'])
        best_lam = max(lam_dict.keys(), key=lambda lam: lam_dict[lam]['mean'])
        d_ = (best['mean'] - e0) * 100
        if d_ > 0.5:
            out.append(f'- `{kind}` in `{space}`: best λ={best_lam} → {best["mean"]*100:.2f}%, '
                       f'Δ over λ=0 endpoint ({e0*100:.2f}%) = {d_:+.2f}pp. '
                       f'λ=1 endpoint = {e1*100:.2f}%.')
    return out


if __name__ == '__main__':
    main()
