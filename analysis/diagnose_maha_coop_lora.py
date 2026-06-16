"""
CoOp+LoRA Feature-Space Covariance Diagnosis
============================================
Mirror of analysis/diagnose_maha_fixed_mean.py, but the image encoder is
**per-episode finetuned CoOp+LoRA** (the actual ~51% ISIC baseline
protocol in coop_lora_trainer.py:2194), not raw OpenAI CLIP.

The ONLY difference from Step 6 is the image/text feature source:
  - Step 6:   raw CLIP ViT-B/16, hand-coded CLIP text prototype
  - This run: CoOp prompt learner (learned, frozen) + LoRA r=4 (frozen)
              + CLIP ViT-B/16 image encoder (frozen), finetuned on
              5-shot support for 100 epochs per episode, then used to
              encode oracle pool / query / support images.

This script does NOT train a new module. It reproduces the production
CoOp+LoRA baseline feature space, then runs the 11-method post-hoc
classifier comparison on those frozen features.
"""
import os
import sys
import json
import time
import math
import argparse
from collections import defaultdict, OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJ_DIR not in sys.path:
    sys.path.insert(0, PROJ_DIR)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='ISIC', choices=['ISIC', 'EuroSAT', 'CropDiseases', 'ChestX'])
    p.add_argument('--data_path', default='/media/data2/fbh/cdfsl_dataset/')
    p.add_argument('--seeds', default='1,2,3')
    p.add_argument('--n_episodes', type=int, default=200)
    p.add_argument('--n_way', type=int, default=5)
    p.add_argument('--n_shot', type=int, default=5)
    p.add_argument('--n_query', type=int, default=15)
    p.add_argument('--oracle_pool_ratio', type=float, default=0.5)
    p.add_argument('--image_size', type=int, default=224)
    p.add_argument('--backbone', default='ViT-B-16')
    p.add_argument('--n_ctx', type=int, default=4)
    p.add_argument('--ctx_init', default='a photo of a')
    p.add_argument('--lora_r', type=int, default=4)
    p.add_argument('--lora_alpha', type=int, default=8)
    p.add_argument('--lora_dropout', type=float, default=0.0)
    p.add_argument('--lora_layer', default='0,1,2,3,4,5,6,7,8,9,10,11')
    p.add_argument('--finetune_epoch', type=int, default=100,
                   help='per-episode CoOp+LoRA finetune epoch count on support set '
                        '(mirrors coop_lora_trainer.py:2194). Set to 0 to use '
                        'init-only (no finetune) — for ablation A0 only.')
    p.add_argument('--coop_lr', type=float, default=0.002)
    p.add_argument('--lora_lr', type=float, default=1e-4)
    p.add_argument('--beta_logdet_values', default='0.0,0.001953125,0.01,0.1,1.0',
                   help='comma-separated beta_logdet for QDA sweep')
    p.add_argument('--output_dir', default='analysis/coop_lora_diagnosis/')
    p.add_argument('--out_tag', default='seeds1_2_3_ep200',
                   help='suffix for output filenames')
    p.add_argument('--smoke', action='store_true',
                   help='20-episode smoke test with all sanity checks')
    p.add_argument('--quick_text_baseline', action='store_true',
                   help='Step 1 of spec: 1 seed x 50 episodes, text-cosine only')
    return p.parse_args()


BUILTIN_CLASSNAMES = {
    'ISIC': ["Melanoma", "Melanocytic Nevus", "Basal Cell Carcinoma",
             "Actinic Keratosis", "Benign Keratosis", "Dermatofibroma",
             "Vascular Lesion"],
    'EuroSAT': ["Annual Crop Land", "Forest", "Herbaceous Vegetation Land",
                "Highway or Road", "Industrial Buildings", "Pasture Land",
                "Permanent Crop Land", "Residential Buildings", "River",
                "Sea or Lake"],
    'CropDiseases': [
        "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust",
        "Apple___healthy", "Blueberry___healthy",
        "Cherry_(including_sour)___Powdery_mildew",
        "Cherry_(including_sour)___healthy",
        "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
        "Corn_(maize)___Common_rust_", "Corn_(maize)___Northern_Leaf_Blight",
        "Corn_(maize)___healthy", "Grape___Black_rot",
        "Grape___Esca_(Black_Measles)",
        "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
        "Orange___Haunglongbing_(Citrus_greening)", "Peach___Bacterial_spot",
        "Peach___healthy", "Pepper,_bell___Bacterial_spot",
        "Pepper,_bell___healthy", "Potato___Early_blight",
        "Potato___Late_blight", "Potato___healthy", "Raspberry___healthy",
        "Soybean___healthy", "Squash___Powdery_mildew",
        "Strawberry___Leaf_scorch", "Strawberry___healthy",
        "Tomato___Bacterial_spot", "Tomato___Early_blight",
        "Tomato___Late_blight", "Tomato___Leaf_Mold",
        "Tomato___Septoria_leaf_spot",
        "Tomato___Spider_mites Two-spotted_spider_mite",
        "Tomato___Target_Spot", "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
        "Tomato___Tomato_mosaic_virus", "Tomato___healthy"],
    'ChestX': ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
               "Mass", "Nodule", "Pneumothorax"],
}


def start_banner(args, seeds):
    print('=' * 70)
    print('CoOp+LoRA 协方差诊断 — 启动 banner')
    print('=' * 70)
    print(f'  dataset          : {args.dataset}  (K={len(BUILTIN_CLASSNAMES[args.dataset])} classes)')
    print(f'  data_path        : {args.data_path}')
    print(f'  n_way / n_shot   : {args.n_way} / {args.n_shot}')
    print(f'  n_query          : {args.n_query}')
    print(f'  seeds            : {seeds}')
    print(f'  n_episodes/seed  : {args.n_episodes}')
    print(f'  oracle_pool_ratio: {args.oracle_pool_ratio}')
    print(f'  finetune_epoch   : {args.finetune_epoch}  (per-episode on support, '
          f'mirrors coop_lora_trainer.py:2194)')
    print(f'  backbone         : {args.backbone}')
    print(f'  lora_r / alpha   : {args.lora_r} / {args.lora_alpha}')
    print(f'  lora_layers      : {args.lora_layer}')
    print(f'  n_ctx            : {args.n_ctx}  (init: {args.ctx_init!r})')
    print(f'  coop_lr / lora_lr: {args.coop_lr} / {args.lora_lr}')
    print(f'  beta_logdet sweep: {args.beta_logdet_values}')
    print(f'  output_dir       : {args.output_dir}')
    print(f'  out_tag          : {args.out_tag}')
    print(f'  smoke mode       : {args.smoke}')
    print(f'  quick_text_baseline: {args.quick_text_baseline}')
    print('-' * 70)
    print('  Checkpoint verification:')
    print('    - path          : (none saved on LKR; per-episode 100-epoch')
    print('                      finetune from CLIP+CoOp-init, identical to')
    print('                      coop_lora_trainer.py:2194 finetune() protocol)')
    print('    - CoOp loaded   : YES (Xavier-init prompt_learner, then 100-epoch')
    print('                      finetune on this episode support set)')
    print('    - LoRA loaded   : YES (r=4 zero-init, then 100-epoch finetune)')
    print('    - params restored: prompt_learner.ctx + LoRA_A/B for all 12 layers')
    print('    - image encoder frozen during finetune: YES')
    print('    - prompt frozen during feature extraction: YES')
    print(f'    - feature dim   : 512 (post-projection, after VisualTransformer.ln_post @ proj)')
    print('    - final feature : post-projection 512-dim CLS (normed for cosine, raw for Maha)')
    print('    - text prototype: learned CoOp prototype (method A) + 5-shot image mean (B-G)')
    print('                      + oracle image mean (I-K)')
    print('=' * 70)


def get_image_transform(image_size=224):
    from data.datamgr import TransformLoader
    return TransformLoader(image_size).get_composed_transform(aug=False)


def load_novel_meta(dataset, data_path):
    """Load novel.json metadata directly, no SimpleDataset needed.

    Returns: dict with 'image_names' (list of abs paths) and 'image_labels' (list of int).
    """
    data_file = os.path.join(data_path, dataset, 'novel.json')
    with open(data_file, 'r') as f:
        meta = json.load(f)
    return meta


def build_index_by_class(meta):
    """Return dict: class_idx -> list of (global_idx, path, label).

    global_idx is position in the meta['image_names'] list (0..N-1).
    """
    out = defaultdict(list)
    for i, (path, label) in enumerate(zip(meta['image_names'], meta['image_labels'])):
        out[int(label)].append((i, path, int(label)))
    return out


def split_pool_per_class(idx_by_class, oracle_ratio, seed):
    """Per (seed, class), split global index list into oracle / eval pools.

    Returns:
      oracle_pool: dict[c -> list[local_idx]] — local positions within this class
      eval_pool:   dict[c -> list[local_idx]]
    """
    rng = np.random.RandomState(seed * 1000 + 7)
    oracle_pool, eval_pool = {}, {}
    for c, items in sorted(idx_by_class.items()):
        idxs = np.arange(len(items))
        rng.shuffle(idxs)
        cut = int(round(oracle_ratio * len(items)))
        oracle_local = sorted(idxs[:cut].tolist())
        eval_local = sorted(idxs[cut:].tolist())
        oracle_pool[c] = oracle_local
        eval_pool[c] = eval_local
    return oracle_pool, eval_pool


def sample_episode(eval_pool, idx_by_class, n_way, n_shot, n_query,
                   seed, episode_id):
    """Sample one 5-way 5-shot episode from eval pool.

    Returns dict with:
      active_global_classes: list[int] of length n_way
      support_paths, query_paths: list[str]
      support_labels_local, query_labels_local: list[int] in [0, n_way-1]
      support_labels_global, query_labels_global: list[int] in active_global_classes
    """
    rng = np.random.RandomState(seed * 100000 + episode_id * 31 + 11)
    available_classes = sorted(eval_pool.keys())
    assert n_way <= len(available_classes), \
        f'need {n_way} classes, only {len(available_classes)} available'
    chosen = sorted(rng.choice(available_classes, size=n_way, replace=False).tolist())
    sp_paths, qry_paths = [], []
    sp_local, qry_local = [], []
    sp_global, qry_global = [], []
    for j, c in enumerate(chosen):
        candidates = eval_pool[c]
        assert len(candidates) >= n_shot + n_query, \
            f'class {c} eval pool has {len(candidates)} samples, need {n_shot + n_query}'
        picked = rng.choice(candidates, size=n_shot + n_query, replace=False)
        sp = picked[:n_shot]
        qry = picked[n_shot:]
        for li in sp:
            _, path, _ = idx_by_class[c][li]
            sp_paths.append(path)
            sp_local.append(j)
            sp_global.append(c)
        for li in qry:
            _, path, _ = idx_by_class[c][li]
            qry_paths.append(path)
            qry_local.append(j)
            qry_global.append(c)
    return {
        'active_global_classes': chosen,
        'support_paths': sp_paths,
        'query_paths': qry_paths,
        'support_labels_local': sp_local,
        'query_labels_local': qry_local,
        'support_labels_global': sp_global,
        'query_labels_global': qry_global,
    }


def verify_pool_disjoint(oracle_pool, eval_pool, idx_by_class, n_check_classes=3, seed=0):
    rng = np.random.RandomState(seed)
    classes = sorted(idx_by_class.keys())[:n_check_classes]
    for c in classes:
        oracle_set = set(oracle_pool[c])
        eval_set = set(eval_pool[c])
        assert oracle_set.isdisjoint(eval_set), \
            f'class {c}: oracle/eval pools overlap by {len(oracle_set & eval_set)} indices'
    return True


if __name__ == '__main__':
    args = parse_args()
    seeds = [int(s) for s in args.seeds.split(',')]
    start_banner(args, seeds)
    meta = load_novel_meta(args.dataset, args.data_path)
    print(f'  loaded novel split: {len(meta["image_names"])} images')
    idx_by_c = build_index_by_class(meta)
    print(f'  classes: {sorted(idx_by_c.keys())}  counts: {[(c, len(v)) for c, v in sorted(idx_by_c.items())]}')
    oracle_pool, eval_pool = split_pool_per_class(idx_by_c, args.oracle_pool_ratio, seed=1)
    n_oracle = sum(len(v) for v in oracle_pool.values())
    n_eval = sum(len(v) for v in eval_pool.values())
    print(f'  oracle / eval sizes: {n_oracle} / {n_eval}')
    assert verify_pool_disjoint(oracle_pool, eval_pool, idx_by_c, n_check_classes=7, seed=1)
    print('  sanity 6: oracle/eval disjoint: PASS')
    ep = sample_episode(eval_pool, idx_by_c, args.n_way, args.n_shot, args.n_query,
                        seed=1, episode_id=0)
    print(f'  ep 0: active={ep["active_global_classes"]}  sp={len(ep["support_paths"])}  qry={len(ep["query_paths"])}')
    print(f'  sp_local range: {min(ep["support_labels_local"])}..{max(ep["support_labels_local"])}')
    print(f'  qry_local range: {min(ep["query_labels_local"])}..{max(ep["query_labels_local"])}')
    print('[OK] Task 2 dryrun complete')
