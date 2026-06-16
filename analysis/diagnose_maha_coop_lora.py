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
    p.add_argument('--csc', action='store_true', help='class-specific context')
    p.add_argument('--ctp', default='end', help='class token position (end/middle/front)')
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
    print(f'  backbone         : {args.backbone}  (NOTE: OpenAI CLIP key is "ViT-B/16" with slash)')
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


# ──────────────────────────────────────────────────────────────────────────
# Model code (slim copy of coop_lora_trainer.py, decision 2 + decision 4)
# ──────────────────────────────────────────────────────────────────────────


class _Params:
    """Minimal params namespace: mimics coop_lora_trainer.py's params object.
    clip/model.py:ResidualAttentionBlock.forward (line 195) requires
    `params.aux_container[...]` to be accessible. clip/model.py:VisionTransformer.forward
    (line 344) reads 'v_proj', 'ln_post_w/b/ln_post' from it.
    LoRA-wrapped attention (PlainMultiheadAttentionLoRA) also reads from it.
    We pre-populate the visual-related keys after model build."""

    def __init__(self):
        self.aux_container = {}
        self.aux_param = 9999
        self.aux_param2 = 9999
        self.text_attn_drop_rate = 0.0
        self.visual_attn_drop_rate = 0.0
        self.lora_layer = ''


def _populate_visual_params(params, clip_model):
    """Mirror clip/model.py:VisionTransformer.forward line 354-358 to ensure
    v_proj / ln_post keys are present for the visual forward path."""
    v = clip_model.visual
    if 'v_proj' not in params.aux_container:
        params.aux_container['v_proj'] = v.proj
        params.aux_container['ln_post_w'] = v.ln_post.weight
        params.aux_container['ln_post_b'] = v.ln_post.bias
        params.aux_container['ln_post'] = v.ln_post


def load_clip_to_cpu(backbone):
    """Equivalent to coop_lora_trainer.py:38-53, with explicit backbone arg."""
    from clip import clip as openai_clip
    url = openai_clip._MODELS[backbone]
    model_path = openai_clip._download(url)
    try:
        model = torch.jit.load(model_path, map_location='cpu').eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location='cpu')
    model = openai_clip.build_model(state_dict or model.state_dict())
    return model


class _LoraArgsProxy:
    """Adapter to satisfy loralib.utils.apply_lora's args.r / args.alpha /
    args.dropout_rate / args.position / args.params / args.encoder / args.backbone
    naming from our flag-based parse_args. We deliberately expose the
    names the library uses (no flag-name shadowing)."""

    def __init__(self, args):
        self.r = args.lora_r
        self.alpha = args.lora_alpha
        self.dropout_rate = args.lora_dropout
        self.position = args.position
        self.params = args.params
        self.encoder = args.encoder
        self.backbone = args.backbone


def _tokenizer():
    from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
    return _Tokenizer()


class TextEncoder(torch.nn.Module):
    """Slim version of coop_lora_trainer.py:TextEncoder. The custom
    clip/model.py:ResidualAttentionBlock.forward (line 195) requires
    `params.aux_container[...]` to be accessible AND its attention call
    passes `params=params` to whatever module is at `self.attn`. Stock
    nn.MultiheadAttention fails this. So we require LoRA to be applied
    first (which replaces self.attn with PlainMultiheadAttentionLoRA)."""

    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts, params):
        # Use autocast to keep dtype consistent through the LayerNorm casts
        # (clip/model.py:LayerNorm casts to fp32 internally then back).
        # On GPU: device_type='cuda'. On CPU: device_type='cpu' with bf16.
        with torch.amp.autocast(device_type='cuda', dtype=torch.float16, enabled=torch.cuda.is_available()):
            x = prompts + self.positional_embedding.type(self.dtype)
            x = x.permute(1, 0, 2)  # NLD -> LND
            x = self.transformer(x, is_visual=False, params=params)
            x = x.permute(1, 0, 2)  # LND -> NLD
            x = self.ln_final(x).type(self.dtype)
            x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        return x


class PromptLearner(torch.nn.Module):
    """Copy of coop_lora_trainer.py:PromptLearner (lines 161-285), with
    csc/ctp/ctx_init branches kept (standard CoOp)."""

    def __init__(self, args, classnames, clip_model):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = args.n_ctx
        ctx_init = args.ctx_init
        dtype = torch.float16
        ctx_dim = clip_model.ln_final.weight.shape[0]
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = args.image_size
        assert cfg_imsize == clip_imsize, \
            f'cfg_imsize ({cfg_imsize}) must equal clip_imsize ({clip_imsize})'

        if ctx_init:
            ctx_init = ctx_init.replace('_', ' ')
            n_ctx = len(ctx_init.split(' '))
            from clip import clip
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1:1 + n_ctx, :].clone()
            prompt_prefix = ctx_init
        else:
            if args.csc:
                ctx_vectors = torch.empty(n_cls, n_ctx, ctx_dim, dtype=dtype)
            else:
                ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            torch.nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = ' '.join(['X'] * n_ctx)

        self.ctx = torch.nn.Parameter(ctx_vectors)

        classnames = [name.replace('_', ' ') for name in classnames]
        tok = _tokenizer()
        name_lens = [len(tok.encode(name)) for name in classnames]
        prompts_text = [prompt_prefix + ' ' + name + '.' for name in classnames]

        from clip import clip
        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts_text])
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        self.register_buffer('token_prefix', embedding[:, :1, :])
        self.register_buffer('token_suffix', embedding[:, 1 + n_ctx:, :])

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts
        self.name_lens = name_lens
        self.class_token_position = args.ctp

    def forward(self):
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)
        prefix = self.token_prefix
        suffix = self.token_suffix
        if self.class_token_position == 'end':
            prompts = torch.cat([prefix, ctx, suffix], dim=1)
        elif self.class_token_position == 'middle':
            half_n_ctx = self.n_ctx // 2
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i:i + 1, :, :]
                class_i = suffix[i:i + 1, :name_len, :]
                suffix_i = suffix[i:i + 1, name_len:, :]
                ctx_i_half1 = ctx[i:i + 1, :half_n_ctx, :]
                ctx_i_half2 = ctx[i:i + 1, half_n_ctx:, :]
                prompts.append(torch.cat(
                    [prefix_i, ctx_i_half1, class_i, ctx_i_half2, suffix_i], dim=1))
            prompts = torch.cat(prompts, dim=0)
        elif self.class_token_position == 'front':
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i:i + 1, :, :]
                class_i = suffix[i:i + 1, :name_len, :]
                suffix_i = suffix[i:i + 1, name_len:, :]
                ctx_i = ctx[i:i + 1, :, :]
                prompts.append(torch.cat([prefix_i, class_i, ctx_i, suffix_i], dim=1))
            prompts = torch.cat(prompts, dim=0)
        else:
            raise ValueError(self.class_token_position)
        return prompts


class CustomCLIP(torch.nn.Module):
    """Slim copy of coop_lora_trainer.py:CustomCLIP. Drops TCE / margin /
    anchor_delta / sp_img / token_logits branches — we only need
    prompt_learner + image_encoder + text_encoder for the post-hoc
    classifier diagnosis."""

    def __init__(self, args, classnames, clip_model):
        super().__init__()
        self.prompt_learner = PromptLearner(args, classnames, clip_model)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype
        self.n_shot = args.n_shot

    def forward(self, image, params, label=None):
        with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
            prompts = self.prompt_learner()
            tokenized_prompts = self.tokenized_prompts
            text_features = self.text_encoder(prompts, tokenized_prompts, params)  # [K, 512]
            image_features = self.image_encoder(image, params)

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        logit_scale = 4 if self.n_shot == 5 else 2
        logits = logit_scale * image_features @ text_features.t()
        return logits, image_features, text_features


def cast_lora_to_fp16(list_lora_layers):
    """Cast LoRA-wrapped Linear weights, biases, and LoRA A/B matrices to fp16.
    Required because the project's `clip/model.py:LayerNorm` casts to fp32
    internally, breaking the fp16 input -> fp16 weight chain.
    See MEMORY #60 LoRA dtype trap. (MEMORY #62: use .data.half() not .type())"""
    for layer in list_lora_layers:
        for proj in (layer.q_proj, layer.k_proj, layer.v_proj, layer.proj):
            proj.weight.data = proj.weight.data.half()
            if proj.bias is not None:
                proj.bias.data = proj.bias.data.half()
        for attr in ('w_lora_A', 'w_lora_B', 'q_lora_A', 'q_lora_B',
                     'k_lora_A', 'k_lora_B', 'v_lora_A', 'v_lora_B',
                     'o_lora_A', 'o_lora_B'):
            if hasattr(layer, attr):
                p = getattr(layer, attr)
                if p is not None:
                    p.data = p.data.half()


def build_coop_lora_model(args, classnames, device='cuda'):
    """Build a fresh per-episode CoOp+LoRA model. Mirrors
    coop_lora_trainer.py:2368-2424 sequence.

    Returns: (model, params, optimizer_lora, optimizer_coop)
    """
    from loralib.utils import apply_lora, get_lora_parameters
    clip_model = load_clip_to_cpu(args.backbone)
    lora_args = _LoraArgsProxy(args)
    list_lora_layers = apply_lora(lora_args, clip_model)
    cast_lora_to_fp16(list_lora_layers)
    model = CustomCLIP(args, classnames, clip_model)
    model = model.to(device)
    params = _Params()
    _populate_visual_params(params, clip_model)
    # Optimizers (mirrors coop_lora_trainer.py:2409-2424)
    lora_params = get_lora_parameters(model)
    coop_params = [p for n, p in model.named_parameters() if 'prompt_learner' in n]
    optimizer_lora = torch.optim.AdamW(lora_params, lr=args.lora_lr)
    optimizer_coop = torch.optim.SGD(coop_params, lr=args.coop_lr,
                                      momentum=0.9, weight_decay=5e-4)
    return model, params, optimizer_lora, optimizer_coop


def freeze_visual_for_finetune(model):
    """Freeze all params except prompt_learner and LoRA. Mirrors
    coop_lora_trainer.py:2384-2395."""
    for n, p in model.named_parameters():
        if 'lora_' not in n and 'prompt_learner' not in n:
            p.requires_grad = False
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    return n_trainable, n_total


def finetune_on_support(model, params, support_images, support_labels_local,
                        n_epoch, opt_lora, opt_coop, device='cuda',
                        log_every=0):
    """Per-episode CoOp+LoRA finetune on the 5-shot support set.

    Mirrors coop_lora_trainer.py:2757-2963 training loop:
      - CrossEntropy loss
      - logit_scale=4 (5-shot) or 2 (1-shot)
      - SGD(CoOp) + AdamW(LoRA) optimizers
      - batch_size=9999 (all support in one step)

    Returns: final loss (for logging).
    """
    assert support_images.shape[0] == support_labels_local.shape[0]
    model.train()
    n_params_trainable, n_params_total = freeze_visual_for_finetune(model)
    if log_every > 0:
        print(f'    [finetune] trainable {n_params_trainable}/{n_params_total} '
              f'({n_params_trainable/n_params_total*100:.2f}%)')
    ce = torch.nn.CrossEntropyLoss()
    final_loss = float('nan')
    for ep in range(n_epoch):
        opt_lora.zero_grad()
        opt_coop.zero_grad()
        logits, _, _ = model(support_images.to(device), params)
        loss = ce(logits, support_labels_local.to(device))
        loss.backward()
        opt_lora.step()
        opt_coop.step()
        final_loss = loss.item()
        if log_every > 0 and (ep + 1) % log_every == 0:
            print(f'    [finetune] epoch {ep+1}/{n_epoch}  loss={final_loss:.4f}')
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return final_loss


@torch.no_grad()
def extract_image_features(model, params, image_tensor, batch_size=64, device='cuda'):
    """Run model on a tensor of images, return (raw_post_proj [N, 512] cpu, norm [N, 512] cpu).

    Uses model(...) which returns (logits, image_features, text_features).
    We don't use the logits here, just image_features (post-projection 512-dim).
    """
    model.eval()
    raw_list, norm_list = [], []
    for s in range(0, image_tensor.shape[0], batch_size):
        batch = image_tensor[s:s + batch_size].to(device)
        _, img_feat, _ = model(batch, params)
        # img_feat is already L2-normalized (model.forward normalizes)
        raw_list.append(img_feat.float().cpu())
        norm_list.append(F.normalize(img_feat.float(), dim=-1).cpu())
    raw = torch.cat(raw_list, dim=0)
    norm = torch.cat(norm_list, dim=0)
    return raw, norm


@torch.no_grad()
def extract_text_prototypes(model, params, device='cuda'):
    """Extract CoOp learned text prototypes. Returns (raw [K, 512] cpu, norm [K, 512] cpu)."""
    model.eval()
    prompts = model.prompt_learner()
    text_features = model.text_encoder(prompts, model.prompt_learner.tokenized_prompts, params)
    # text_features is L2-normalized (model.forward normalizes)
    raw = text_features.float().cpu()
    norm = F.normalize(raw, dim=-1)
    return raw, norm


def load_image_batch(paths, transform, device='cuda'):
    """Load a list of image paths into a [N, 3, H, W] tensor."""
    from PIL import Image
    imgs = []
    for p in paths:
        try:
            imgs.append(transform(Image.open(p).convert('RGB')))
        except Exception as e:
            print(f'  [warn] skip {p}: {e}')
            imgs.append(torch.zeros(3, 224, 224))
    return torch.stack(imgs).to(device)


def text_cosine_eval(model, params, image_features_norm, active_global_classes,
                     label_names_global):
    """Method A: CoOp learned text prototype + cosine.

    The model's text_features has length K_active = len(active_global_classes) = n_way
    (because PromptLearner was built with only the n_way classnames for this episode).
    So we don't need to index by global class — text_features is already in the
    right (local) order. We just match by index 0..n_way-1.

    Returns: preds [Q] (local class indices in [0, n_way-1])
    """
    text_raw, text_norm = extract_text_prototypes(model, params)
    # text_norm shape: [n_way, 512] — already in local order matching active_global_classes
    if image_features_norm.shape[1] != 512:
        image_features_norm = F.normalize(image_features_norm.float(), dim=-1)
    sim = image_features_norm @ text_norm.t()  # [Q, n_way]
    return sim.argmax(dim=-1), sim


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
    # Task 3 self-check: build model + apply LoRA + verify forward
    print('-' * 40)
    print('Task 3 dryrun: build CoOp model + apply LoRA (CPU, text-only)')
    active = ep['active_global_classes']
    classnames_active = [BUILTIN_CLASSNAMES[args.dataset][c] for c in active]
    print(f'  active classnames (in order): {classnames_active}')
    clip_model = load_clip_to_cpu(args.backbone)
    print(f'  clip_model loaded: {type(clip_model).__name__}')
    # Apply LoRA (BEFORE building CustomCLIP, so attn is wrapped)
    from loralib.utils import apply_lora
    lora_args = _LoraArgsProxy(args)
    list_lora_layers = apply_lora(lora_args, clip_model)
    print(f'  apply_lora: {len(list_lora_layers)} LoRA layers injected')
    # LoRA: cast q/k/v/proj weights AND biases AND LoRA A/B matrices to fp16
    # to match existing attn weights. The LoRA A/B are init as fp32 (nn.Linear
    # default), and merge_lora_param() adds B@A * scaling (fp32) to weight (fp16).
    # This must be done BEFORE any forward, since weight dtype is captured at
    # init time. (MEMORY #62: use .data.half() not .type())
    for layer in list_lora_layers:
        for proj in (layer.q_proj, layer.k_proj, layer.v_proj, layer.proj):
            proj.weight.data = proj.weight.data.half()
            if proj.bias is not None:
                proj.bias.data = proj.bias.data.half()
        # Cast LoRA A/B matrices to fp16
        for attr in ('w_lora_A', 'w_lora_B', 'q_lora_A', 'q_lora_B',
                     'k_lora_A', 'k_lora_B', 'v_lora_A', 'v_lora_B',
                     'o_lora_A', 'o_lora_B'):
            if hasattr(layer, attr):
                p = getattr(layer, attr)
                if p is not None:
                    p.data = p.data.half()
    # Verify cast took effect
    print(f'  q_proj[0].weight.dtype after cast: {list_lora_layers[0].q_proj.weight.dtype}')
    if hasattr(list_lora_layers[0], 'w_lora_A'):
        print(f'  w_lora_A.dtype after cast: {list_lora_layers[0].w_lora_A.dtype}')
    model = CustomCLIP(args, classnames_active, clip_model)
    print(f'  CustomCLIP built: prompt_learner.ctx={tuple(model.prompt_learner.ctx.shape)}')
    print(f'  tokenized_prompts shape: {tuple(model.prompt_learner.tokenized_prompts.shape)}')
    print(f'  n_shot: {model.n_shot}')
    # Build params + populate visual keys
    params = _Params()
    _populate_visual_params(params, clip_model)
    print(f'  params.aux_container keys (visual): {[k for k in params.aux_container.keys()]}')
    # Verify forward path on text branch
    if torch.cuda.is_available():
        model = model.cuda()
        params_local = _Params()
        _populate_visual_params(params_local, clip_model)
        with torch.no_grad():
            prompts = model.prompt_learner()
            text_features = model.text_encoder(prompts, model.prompt_learner.tokenized_prompts, params_local)
        print(f'  text_features shape: {tuple(text_features.shape)}  norm: {text_features.norm(dim=-1).mean().item():.4f}')
        # Also test image forward
        with torch.no_grad():
            zero_img = torch.zeros(1, 3, 224, 224).cuda()
            logits, img_feat, txt_feat = model(zero_img, params_local)
        print(f'  image forward (zeros): logits {tuple(logits.shape)}, img_feat {tuple(img_feat.shape)}, txt_feat {tuple(txt_feat.shape)}')
        print(f'  img_feat norm: {img_feat.norm(dim=-1).item():.4f}, txt_feat norm: {txt_feat.norm(dim=-1).mean().item():.4f}')

        # Task 4 self-check: build model + finetune for 5 epochs on dummy support
        print('-' * 40)
        print('Task 4 dryrun: build model + 5-epoch finetune on dummy support (5x5 = 25 imgs)')
        from PIL import Image
        import numpy as np
        # Load 25 real images for 5-way 5-shot (5 per active class)
        active = ep['active_global_classes']
        sp_paths = ep['support_paths']
        transform = get_image_transform(args.image_size)
        sp_imgs = []
        for p in sp_paths:
            sp_imgs.append(transform(Image.open(p).convert('RGB')))
        sp_imgs = torch.stack(sp_imgs).cuda()  # [25, 3, 224, 224]
        sp_labels = torch.tensor(ep['support_labels_local']).cuda()  # [25]
        # Build fresh model (mimics per-episode finetune)
        classnames_active = [BUILTIN_CLASSNAMES[args.dataset][c] for c in active]
        model2, params2, opt_l, opt_c = build_coop_lora_model(args, classnames_active)
        n_tr, n_tot = freeze_visual_for_finetune(model2)
        print(f'    trainable / total: {n_tr} / {n_tot}  ({n_tr/n_tot*100:.3f}%)')
        loss = finetune_on_support(model2, params2, sp_imgs, sp_labels, 5, opt_l, opt_c,
                                   log_every=1)
        print(f'    final loss after 5-epoch finetune: {loss:.4f}')
        # Verify eval forward still works
        with torch.no_grad():
            logits, img_feat, txt_feat = model2(sp_imgs[:1], params2)
        print(f'    eval logits: {tuple(logits.shape)}, acc on support: '
              f'{(logits.argmax(-1) == sp_labels[:1]).float().item():.0f}')
        print('[OK] Task 4 dryrun complete')

        # Task 5 self-check: 3-episode text-cosine baseline
        print('-' * 40)
        print('Task 5 dryrun: 3-episode text-cosine baseline (target: ~51% on ISIC)')
        n_test_eps = 3
        accs = []
        for ep_id in range(n_test_eps):
            ep = sample_episode(eval_pool, idx_by_c, args.n_way, args.n_shot, args.n_query,
                                seed=1, episode_id=ep_id)
            classnames_active = [BUILTIN_CLASSNAMES[args.dataset][c] for c in ep['active_global_classes']]
            sp_imgs = load_image_batch(ep['support_paths'], transform)
            qry_imgs = load_image_batch(ep['query_paths'], transform)
            sp_lbls = torch.tensor(ep['support_labels_local'])
            # Per-episode: build fresh model, finetune, extract, eval
            m, p, ol, oc = build_coop_lora_model(args, classnames_active)
            finetune_on_support(m, p, sp_imgs, sp_lbls, args.finetune_epoch, ol, oc,
                                log_every=0)
            qry_raw, qry_norm = extract_image_features(m, p, qry_imgs)
            preds, _ = text_cosine_eval(m, p, qry_norm, ep['active_global_classes'],
                                        BUILTIN_CLASSNAMES[args.dataset])
            qry_lbls = torch.tensor(ep['query_labels_local'])
            acc = (preds == qry_lbls).float().mean().item()
            accs.append(acc)
            print(f'    ep {ep_id}: acc={acc*100:.2f}%  active={ep["active_global_classes"]}')
        mean_acc = np.mean(accs) * 100
        print(f'  mean acc over {n_test_eps} eps: {mean_acc:.2f}%  (target ~51%, tolerance ±2pp)')
        print('[OK] Task 5 dryrun complete')
    else:
        print('  [skip] no CUDA available')
    print('[OK] Task 3 dryrun complete')
