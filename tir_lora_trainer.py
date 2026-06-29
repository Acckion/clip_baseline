"""
TIR-LoRA: Token Importance Recalibration + CLIP-LoRA-Vision.

Re-implementation from scratch following the paper
"Addressing Exacerbated Attention Sink for Source-Free Cross-Domain Few-Shot Learning"
(arXiv:2605.25799v1). No reference to prior in-repo TIR code.

Hyper-parameters (Sec. Experiments, Tab. design_choice):
    - backbone  : CLIP ViT-B/16
    - TIR layers: insert AFTER block 8 and AFTER block 10 (between 8-9 and 10-11)
    - alpha=3, beta=0.5 (neutrality threshold & intensity)
    - top-k ratio=0.3 of the M=196 patch tokens
    - 100 epochs per episode, 400 episodes for 5-shot
    - LoRA-Vision (q,k,v) following CLIP-LoRA protocol
"""

import argparse
import os
import random
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable

from clip import clip
from data.datamgr import SetDataManager
from loralib.utils import (
    INDEX_POSITIONS_VISION,
    apply_lora,
    get_lora_parameters,
    mark_only_lora_as_trainable,
)


# -----------------------------
# TIR module (Eq.1 - Eq.5)
# -----------------------------
class TokenImportanceRecalibration(nn.Module):
    """Per-token linear re-weighting guided by class-text similarity.

    Paper Eq.1: V' = LN(V) W_p, where W_p is CLIP's visual->text projection
    matrix (a frozen 768->512 weight). We register `proj` as an nn.Parameter
    loaded from `clip_model.visual.proj.weight` (frozen) and apply it directly
    inside the forward pass.

    Inputs:
        visual_tokens : [B, M, D_v]   patch tokens (CLS already stripped)
        text_feats    : [K, D_t]      L2-normalized class text embeddings
        k_ratio       : float         top-k ratio per class (paper: 0.3)

    Output:
        weighted      : [B, M, D_v]   re-weighted visual tokens
        sum_scores    : [B, M]        integer counts in [0, K]
    """

    def __init__(self, visual_dim: int, text_dim: int,
                 wp_weight: torch.Tensor,
                 ln_weight: torch.Tensor = None,
                 ln_bias: torch.Tensor = None,
                 alpha: float = 3.0, beta: float = 0.5,
                 score_mode: str = 'sum',
                 margin_temperature: float = 1.0,
                 margin_topk_neg_k: int = 1,
                 weight_map: str = 'linear'):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.score_mode = score_mode
        self.margin_temperature = float(margin_temperature)
        self.margin_topk_neg_k = int(margin_topk_neg_k)
        self.weight_map = weight_map
        self.visual_dim = visual_dim
        # Paper Eq.1: W_p is CLIP's visual->text projection, frozen.
        # ln_post is a LayerNorm(768); we re-implement F.layer_norm with the
        # exact frozen affine params so behaviour is identical and stable.
        if ln_weight is None or ln_bias is None:
            # Fallback: stand-alone LN, only used for unit tests.
            self._ln_weight = nn.Parameter(torch.ones(visual_dim), requires_grad=False)
            self._ln_bias = nn.Parameter(torch.zeros(visual_dim), requires_grad=False)
        else:
            self._ln_weight = nn.Parameter(ln_weight.detach().clone(),
                                           requires_grad=False)
            self._ln_bias = nn.Parameter(ln_bias.detach().clone(),
                                         requires_grad=False)
        # Eq.1: W_p is CLIP's visual->text projection, frozen.
        self.register_buffer('proj_weight', wp_weight.detach().clone())

    def forward(self, visual_tokens, text_feats, k_ratio: float,
                temper_ratio: float = 1.0):
        B, M, D_v = visual_tokens.shape
        K, D_t = text_feats.shape

        # Eq.1: V' = LN(V) W_p  (using frozen visual.ln_post affine params)
        v = F.layer_norm(visual_tokens,
                         normalized_shape=(self.visual_dim,),
                         weight=self._ln_weight, bias=self._ln_bias)
        v = torch.matmul(v, self.proj_weight)                   # [B, M, D_t]

        # Eq.2: cosine similarity
        v_n = F.normalize(v, dim=-1)
        t_n = F.normalize(text_feats, dim=-1)
        sim = torch.matmul(v_n, t_n.transpose(0, 1))           # [B, M, K]
        if temper_ratio != 1.0:
            # Hypothesis from paper §4 "temper ratio = 0.5": scale cosine
            # similarity before topk. Equivalent to sharpening (τ<1) or
            # smoothing (τ>1) the distribution; only the relative ordering
            # matters for topk, so this only affects how aggressively ties
            # are broken.
            sim = sim / temper_ratio

        if self.score_mode == 'sum':
            # --- paper Eq.3-6 path ---
            # Eq.3: top-k per class
            k = max(1, int(round(M * k_ratio)))
            topk_vals, topk_idx = sim.topk(k=k, dim=1)

            # Eq.4: Sum_{b,i} = sum_j S_binary_{b,i,j}
            sum_scores = torch.zeros(B, M, device=visual_tokens.device,
                                     dtype=visual_tokens.dtype)
            sum_scores.scatter_add_(
                1,
                topk_idx.reshape(B, K * k),
                torch.ones(B, K * k, device=visual_tokens.device,
                           dtype=visual_tokens.dtype),
            )

            # Eq.5: w = 1 - beta * (Sum - alpha)  if Sum>0 else 1
            w = torch.where(
                sum_scores > 0,
                1.0 - self.beta * (sum_scores - self.alpha),
                torch.ones_like(sum_scores),
            )
            # Eq.6: V_weighted = w * V  (broadcast over D_v)
            weighted = w.unsqueeze(-1) * visual_tokens
            return weighted, sum_scores

        elif self.score_mode == 'margin':
            # --- margin + weight_map path (user-added improvement on top of paper) ---
            # Replaces paper's Sum with the per-patch decision margin
            #   m_{b,i} = max_sim - mean(top-k_neg neg sims)
            # then applies a chosen weight_map to derive w ∈ R+ per patch.
            #
            # weight_map options (mirror the project's prior-art margin trainer):
            #   - 'linear':     w = 1 + beta * (1 - 2 * sigmoid((m - alpha) / T))
            #   - 'softplus':   w = 1 + beta * (softplus(alpha) - softplus(m)) / softplus(alpha)
            #   - 'relu_norm':  w = 1 + beta * relu(alpha - m) / max(relu(alpha - m))
            #   - 'exp_norm':   w = 1 + beta * exp(-(m - alpha) / T) / mean(...)
            # - default (no map name): original sum-style inhibit+enhance linear formula.
            # Anchor is `alpha` (default 3.0). For typical cosine margins in
            # [0, 1], m < alpha so softplus(m) < softplus(alpha) -> w > 1,
            # i.e. low-margin patches are boosted and high-margin patches are
            # lightly suppressed. This is the inverse of the paper's sum-mode
            # intent and matches the prior-art margin trainer convention.
            sorted_sim, _ = sim.sort(dim=2, descending=True)
            max_sim = sorted_sim[:, :, 0]
            if self.margin_topk_neg_k > 1:
                neg_sim = sorted_sim[:, :, 1:self.margin_topk_neg_k + 1].mean(dim=2)
            else:
                neg_sim = sorted_sim[:, :, 1]
            raw_margin = max_sim - neg_sim
            T = max(self.margin_temperature, 1e-4)
            m = (raw_margin / T).float()

            if self.weight_map == 'sigmoid':
                w = 1.0 + self.beta * (1.0 - 2.0 * torch.sigmoid((m - self.alpha) / T))
            elif self.weight_map == 'softplus':
                sp_a = F.softplus(torch.tensor(self.alpha, dtype=torch.float32,
                                               device=m.device))
                raw = sp_a - F.softplus(m)
                w = 1.0 + self.beta * raw / (sp_a + 1e-8)
            elif self.weight_map == 'relu_norm':
                raw = F.relu(self.alpha - m)
                w = 1.0 + self.beta * raw / (raw.max() + 1e-8)
            elif self.weight_map == 'exp_norm':
                raw = torch.exp(-(m - self.alpha) / T)
                w = 1.0 + self.beta * raw / (raw.mean() + 1e-8)
            else:
                # Default to the sum-mode-style inhibit+enhance linear formula.
                # For margin m this behaves like: m<alpha => boost (>1), m>alpha => suppress.
                weights = torch.ones(B, M, dtype=m.dtype, device=visual_tokens.device)
                mask = m > 0
                weights[mask] = 1.0 - self.beta * (m[mask] - self.alpha)
                w = weights

            w = w.to(sim.dtype)
            weighted = w.unsqueeze(-1) * visual_tokens
            # Return the raw (un-scaled) margin as the diagnostic score.
            return weighted, raw_margin

        else:
            raise ValueError(f"Unknown score_mode: {self.score_mode}")


# -----------------------------
# TIR-augmented visual encoder
# -----------------------------
class TIRVisualEncoder(nn.Module):
    """Re-implements CLIP's visual forward, inserting TIR after selected blocks."""

    def __init__(self, base_visual: nn.Module,
                 text_dim: int,
                 tir_layers=(8, 10),
                 alpha: float = 3.0,
                 beta: float = 0.5,
                 k_ratio: float = 0.3,
                 wp_weight: torch.Tensor = None,
                 ln_weight: torch.Tensor = None,
                 ln_bias: torch.Tensor = None,
                 temper_ratio: float = 1.0,
                 score_mode: str = 'sum',
                 margin_temperature: float = 1.0,
                 margin_topk_neg_k: int = 1,
                 weight_map: str = 'linear'):
        super().__init__()
        self.base = base_visual
        self.tir_layers = set(int(x) for x in tir_layers)
        self.k_ratio = float(k_ratio)
        self.temper_ratio = float(temper_ratio)
        visual_dim = base_visual.transformer.width
        if wp_weight is None:
            raise ValueError('TIR requires wp_weight = clip.visual.proj.weight')
        self.tir = TokenImportanceRecalibration(
            visual_dim, text_dim, wp_weight,
            ln_weight=ln_weight, ln_bias=ln_bias,
            alpha=alpha, beta=beta,
            score_mode=score_mode,
            margin_temperature=margin_temperature,
            margin_topk_neg_k=margin_topk_neg_k,
            weight_map=weight_map)

    def forward(self, image: torch.Tensor, text_feats_norm: torch.Tensor):
        v = self.base
        with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
            x = v.conv1(image)
            x = x.reshape(x.shape[0], x.shape[1], -1)
            x = x.permute(0, 2, 1)
            cls = v.class_embedding.to(x.dtype) + torch.zeros(
                x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
            x = torch.cat([cls, x], dim=1)
            x = x + v.positional_embedding.to(x.dtype)
            x = v.ln_pre(x)
            x = x.permute(1, 0, 2)  # NLD -> LND

            dummy = type('_P', (), {
                'aux_container': {},
                'aux_param': 9999,
                'aux_param2': 9999,
                'text_attn_drop_rate': 0.0,
                'visual_attn_drop_rate': 0.0,
            })()

            for i, block in enumerate(v.transformer.resblocks):
                dummy.aux_container['visual_block_id'] = i
                x = block(x, True, dummy)

                if i in self.tir_layers and text_feats_norm is not None:
                    # LND -> NLD for TIR
                    x_nld = x.permute(1, 0, 2).contiguous()
                    cls_tok = x_nld[:, :1, :]
                    patch_tok = x_nld[:, 1:, :]
                    patch_tok, _ = self.tir(patch_tok, text_feats_norm,
                                            self.k_ratio, self.temper_ratio)
                    x_nld = torch.cat([cls_tok, patch_tok], dim=1)
                    x = x_nld.permute(1, 0, 2)

            x = x.permute(1, 0, 2)  # LND -> NLD
            x = v.ln_post(x[:, 0, :])
            if v.proj is not None:
                x = x @ v.proj
        return x


# -----------------------------
# Args
# -----------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('-dataset', default='multi',
                   help='CropDiseases/EuroSAT/ISIC2018/ChestX/multi')
    p.add_argument('-data_path', default='/home/yxz/cdfsl_dataset', type=str)
    p.add_argument('-split', default='novel', type=str)
    p.add_argument('-test_n_way', default=5, type=int)
    p.add_argument('-n_shot', default=5, type=int)
    # CDFSL benchmark convention uses n_query=75 per class; baseline
    # lora_trainer.py uses 15 which inflates CI. Paper does not specify.
    p.add_argument('-n_query', default=75, type=int)
    p.add_argument('-aug', action='store_true')

    # LoRA (mirrors options_clip_lora, only the bits we use)
    p.add_argument('-backbone', default='ViT-B/16', type=str)
    # Paper Tab.1 main row is "CLIP-LoRA-Vision + TIR".
    p.add_argument('-encoder', default='vision', choices=['vision', 'text', 'both'])
    p.add_argument('-position', default='all', type=str)
    p.add_argument('-params', nargs='+', default=['q', 'k', 'v'])
    p.add_argument('-r', default=16, type=int)
    p.add_argument('-alpha', default=8, type=int)
    p.add_argument('-dropout_rate', default=0.25, type=float)
    p.add_argument('-weight_decay', default=0.0, type=float,
                   help='AdamW weight_decay (CLIP-LoRA original uses 1e-2)')
    p.add_argument('-cosine_lr', action='store_true',
                   help='use CosineAnnealingLR (CLIP-LoRA original)')
    p.add_argument('-use_amp', action='store_true',
                   help='use torch.cuda.amp.GradScaler (CLIP-LoRA original)')
    p.add_argument('-transform_kind', default='default',
                   choices=['default', 'clip_lora'],
                   help='aug pipeline: default=baseline (with ImageJitter) or clip_lora (RRC+HFlip only)')

    # Optim
    p.add_argument('-lr', default=2e-4, type=float)
    p.add_argument('-seed', default=1, type=int)
    p.add_argument('-total_epoch', default=100, type=int)
    p.add_argument('-test_iter_num', default=400, type=int)
    p.add_argument('-mini_batch_size', default=4, type=int,
                   help='support-sample batch size per gradient step '
                        '(CLIP-LoRA uses 4; >n_way*n_shot collapses to single-step)')
    p.add_argument('-ctx_init', default='a photo of a', type=str)

    # TIR (paper)
    p.add_argument('-tir_alpha', default=3.0, type=float)
    p.add_argument('-tir_beta', default=0.5, type=float)
    p.add_argument('-tir_k_ratio', default=0.3, type=float)
    # paper §4 line 12 mentions "temper ratio = 0.5" without defining it in §3.
    # Most plausible interpretation: similarity-temperature scaling before
    # topk. Default 1.0 (no scaling) keeps Eq.2 verbatim; pass 0.5 to match
    # paper's stated value.
    p.add_argument('-temper_ratio', default=1.0, type=float,
                   help='scale cos similarity before topk (1.0 = none, paper §4 says 0.5)')
    p.add_argument('-tir_layers', default='8,10', type=str,
                   help='comma-separated block indices to insert TIR AFTER')

    # Margin + weight_map extension (user-added improvement on top of paper sum).
    # Replaces paper Eq.5 Sum score with per-patch decision margin
    #   m = sim_top1 - mean(topk_neg_k neg sims)
    # then derives w via a chosen weight_map. The anchor is `alpha` (default 3).
    # For typical cosine margins in [0, 1], m < alpha so the softplus map
    # yields w > 1 for low-margin patches (boost) and w < 1 for high-margin
    # ones (suppress) — inverse of paper sum-mode intent; matches the
    # prior-art margin trainer convention.
    # Reference numbers (from prior session log _master_20260602_104201.log,
    # ISIC 20 iter seed=1): sum=50.67, margin_linear=51.00, margin_softplus=52.40.
    p.add_argument('-score_mode', default='sum',
                   choices=['sum', 'margin'],
                   help='TIR token-reweighting formula. '
                        'sum = paper Eq.5 (Sum-based); '
                        'margin = user-added improvement using '
                        'top1-topk_neg margin + weight_map.')
    p.add_argument('-weight_map', default='linear',
                   choices=['linear', 'sigmoid', 'softplus', 'relu_norm', 'exp_norm'],
                   help='weight map applied to the margin score. '
                        'Only used when score_mode=margin. softplus is the '
                        'best-known winner (52.40% vs 51.00% linear vs '
                        '50.67% paper sum at 20 iter ISIC).')
    p.add_argument('-margin_temperature', default=1.0, type=float,
                   help='temperature divisor for margin: m = raw_margin / T '
                        'before the weight_map. T < 1 sharpens the map.')
    p.add_argument('-margin_topk_neg_k', default=1, type=int,
                   help='number of top-K nearest non-top1 classes whose sims '
                        'are averaged to form neg_sim (1 = top2 only).')
    return p.parse_args()


# -----------------------------
# CLIP loader (mirrors lora_trainer.py)
# -----------------------------
def load_clip_to_cpu(args):
    url = clip._MODELS[args.backbone]
    model_path = clip._download(url)
    try:
        model = torch.jit.load(model_path, map_location='cpu').eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location='cpu')
    return clip.build_model(state_dict or model.state_dict())


# -----------------------------
# Text encoder helpers (for TIR text inputs)
# -----------------------------
class _CleanTextEncoder(nn.Module):
    """Minimal text encoder that bypasses the magicked residual block.

    We need text embeddings for the TIR module. Calling
    `clip_model.encode_text` triggers the baseline's modified residual block,
    which forwards a `params` kwarg into the original `nn.MultiheadAttention`.
    When `encoder='vision'` is selected, the text-side attention is NOT
    wrapped by `PlainMultiheadAttentionLoRA` and therefore rejects the kwarg.

    This encoder runs each residual block using the *vanilla* PyTorch path:
        x = x + block.ln_1(x); attn = block.attn(...)
    avoiding the magicked `ResidualAttentionBlock.forward` altogether.
    """

    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype
        # baseline's magicked Transformer does not store attn_mask; pull it
        # from the first residual block (all blocks share the same mask).
        self.attn_mask = self.transformer.resblocks[0].attn_mask

    def forward(self, prompts, tokenized):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        for block in self.transformer.resblocks:
            # Replicate the standard CLIP ResidualAttentionBlock forward,
            # skipping the magicked path that requires a `params` object.
            h = block.ln_1(x)
            attn_mask = self.attn_mask.to(dtype=h.dtype, device=h.device) \
                if self.attn_mask is not None else None
            attn_out, _ = block.attn(h, h, h, need_weights=False,
                                     attn_mask=attn_mask)
            x = x + attn_out
            x = x + block.mlp(block.ln_2(x))
        x = x.permute(1, 0, 2)
        x = self.ln_final(x).type(self.dtype)
        return x[torch.arange(x.shape[0]), tokenized.argmax(dim=-1)] @ self.text_projection


@torch.no_grad()
def encode_text_feats(clip_model, classnames, ctx_init, device):
    """Return L2-normalized class text features [K, D_t] for the current episode."""
    prompts = [ctx_init + ' ' + cn.replace('_', ' ') for cn in classnames]
    tokens = clip.tokenize(prompts).to(device)
    text_enc = _CleanTextEncoder(clip_model).to(device)
    with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
        emb = text_enc(clip_model.token_embedding(tokens).type(clip_model.dtype), tokens)
    feats = emb.float()
    feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats


# -----------------------------
# Train / eval loops
# -----------------------------
def build_label_names():
    return {
        'CropDiseases': [
            "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust",
            "Apple___healthy", "Blueberry___healthy",
            "Cherry_(including_sour)___Powdery_mildew", "Cherry_(including_sour)___healthy",
            "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
            "Corn_(maize)___Common_rust_", "Corn_(maize)___Northern_Leaf_Blight",
            "Corn_(maize)___healthy", "Grape___Black_rot", "Grape___Esca_(Black_Measles)",
            "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
            "Orange___Haunglongbing_(Citrus_greening)", "Peach___Bacterial_spot",
            "Peach___healthy", "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy",
            "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
            "Raspberry___healthy", "Soybean___healthy", "Squash___Powdery_mildew",
            "Strawberry___Leaf_scorch", "Strawberry___healthy",
            "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight",
            "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot",
            "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Target_Spot",
            "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus",
            "Tomato___healthy",
        ],
        'EuroSAT': [
            "Annual Crop Land", "Forest", "Herbaceous Vegetation Land",
            "Highway or Road", "Industrial Buildings", "Pasture Land",
            "Permanent Crop Land", "Residential Buildings", "River", "Sea or Lake",
        ],
        'ISIC': [
            "Melanoma", "Melanocytic Nevus", "Basal Cell Carcinoma",
            "Actinic Keratosis", "Benign Keratosis", "Dermatofibroma",
            "Vascular Lesion",
        ],
        'ISIC2018': [
            "Melanoma", "Melanocytic Nevus", "Basal Cell Carcinoma",
            "Actinic Keratosis", "Benign Keratosis", "Dermatofibroma",
            "Vascular Lesion",
        ],
        'ChestX': [
            "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
            "Mass", "Nodule", "Pneumothorax",
        ],
    }


def evaluate(args, base_clip, tir_enc, text_feats_norm, x):
    tir_enc.eval()
    with torch.no_grad():
        img = tir_enc(x, text_feats_norm).float()
        img = img / img.norm(dim=-1, keepdim=True)
        logit_scale = base_clip.logit_scale.exp()
        logits = logit_scale * img @ text_feats_norm.t()
    return logits


def finetune(args, dataset: str):
    label_names = build_label_names()[dataset]
    n_way = args.test_n_way
    n_support = args.n_shot
    n_query = args.n_query
    iter_num = args.test_iter_num

    image_size = 224
    loadfile = os.path.join(args.data_path, dataset, args.split + '.json')
    datamgr = SetDataManager(image_size, n_way, n_support, n_query,
                             n_eposide=iter_num)
    loader = datamgr.get_data_loader(loadfile, aug=args.aug,
                                      transform_kind=args.transform_kind)

    acc_all = []
    total_num = 0
    tir_layers = tuple(int(s) for s in args.tir_layers.split(',') if s)

    for ep, (x, y) in enumerate(loader):
        idxs = [row[0].item() for row in y]
        cur_classes = [label_names[i] for i in idxs]

        # Fresh CLIP per episode (no weight sharing across episodes)
        clip_model = load_clip_to_cpu(args)
        list_lora = apply_lora(args, clip_model)
        mark_only_lora_as_trainable(clip_model)
        clip_model = clip_model.cuda()

        # Pre-encode class text features for this episode (frozen).
        with torch.no_grad():
            text_feats = encode_text_feats(clip_model, cur_classes,
                                           args.ctx_init, device='cuda')

        # Build TIR encoder sharing CLIP's visual sub-modules (so LoRA is live).
        # CLIP's `visual.proj` is a Parameter (768->512). Pass its data as the
        # frozen W_p of Eq.1. The LN inside Eq.1 is `visual.ln_post` (frozen).
        tir_enc = TIRVisualEncoder(
            base_visual=clip_model.visual,
            text_dim=text_feats.shape[-1],
            tir_layers=tir_layers,
            alpha=args.tir_alpha,
            beta=args.tir_beta,
            k_ratio=args.tir_k_ratio,
            wp_weight=clip_model.visual.proj.data,
            ln_weight=clip_model.visual.ln_post.weight.data,
            ln_bias=clip_model.visual.ln_post.bias.data,
            temper_ratio=args.temper_ratio,
            score_mode=args.score_mode,
            margin_temperature=args.margin_temperature,
            margin_topk_neg_k=args.margin_topk_neg_k,
            weight_map=args.weight_map,
        ).cuda()

        # Freeze non-LoRA params, keep LoRA trainable, and train TIR.
        # `mark_only_lora_as_trainable` only sets non-LoRA to False; LoRA keeps
        # its current flag. We therefore explicitly set LoRA on after the freeze.
        for p in clip_model.parameters():
            p.requires_grad = False
        for n, p in clip_model.named_parameters():
            if 'lora_' in n:
                p.requires_grad = True
        for p in tir_enc.tir.parameters():
            p.requires_grad = True

        params = list(get_lora_parameters(clip_model)) + list(tir_enc.tir.parameters())
        optim = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999),
                                    weight_decay=args.weight_decay)

        n_query = x.size(1) - n_support
        x = x.cuda()
        x_var = Variable(x)
        sup_size = n_way * n_support
        y_a_i = Variable(torch.from_numpy(np.repeat(range(n_way), n_support))).cuda()
        x_a_i = x_var[:, :n_support].contiguous().view(n_way * n_support, *x.size()[2:])
        x_b_i = x_var[:, n_support:].contiguous().view(n_way * n_query, *x.size()[2:])

        tir_enc.train()
        bs = max(1, min(args.mini_batch_size, sup_size))
        # CosineAnnealingLR (CLIP-LoRA original protocol)
        if args.cosine_lr:
            steps_per_episode = args.total_epoch * ((sup_size + bs - 1) // bs)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optim, T_max=steps_per_episode, eta_min=1e-6)
        else:
            scheduler = None
        scaler = torch.cuda.amp.GradScaler() if args.use_amp else None

        for _ in range(args.total_epoch):
            order = np.random.permutation(sup_size)
            for j in range(0, sup_size, bs):
                sel = torch.from_numpy(order[j: j + bs]).cuda()
                z = x_a_i[sel]
                yt = y_a_i[sel]
                optim.zero_grad()
                img = tir_enc(z, text_feats)
                img = img.float()
                img = img / img.norm(dim=-1, keepdim=True)
                logits = clip_model.logit_scale.exp() * img @ text_feats.t()
                loss = F.cross_entropy(logits, yt)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optim)
                    scaler.update()
                else:
                    loss.backward()
                    optim.step()
                if scheduler is not None:
                    scheduler.step()

        logits = evaluate(args, clip_model, tir_enc, text_feats, x_b_i)
        y_q = np.repeat(range(n_way), n_query)
        top1 = logits.topk(1, 1, True, True)[1].cpu().numpy()
        c = float(np.sum(top1[:, 0] == y_q))
        a = c / len(y_q) * 100
        acc_all.append(a)
        m = np.mean(acc_all)
        s = np.std(acc_all)
        ci = 1.96 * s / np.sqrt(len(acc_all))
        print(f"{dataset} ep {ep:3d}/{iter_num}: this={a:.2f} avg={m:.2f}% +- {ci:.2f}%")
        total_num += 1

    m = np.mean(acc_all)
    s = np.std(acc_all)
    ci = 1.96 * s / np.sqrt(len(acc_all))
    print(f"{dataset} TIR-LoRA {iter_num} Test Acc = {m:.2f}% +- {ci:.2f}%")


def main():
    args = parse_args()
    seed = args.seed
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"set seed = {seed}")
    print(f"TIR-LoRA | {args.n_shot}-shot on {args.dataset} | "
          f"score_mode={args.score_mode} "
          f"alpha={args.tir_alpha} beta={args.tir_beta} "
          f"k={args.tir_k_ratio} layers={args.tir_layers}"
          f"{' weight_map='+args.weight_map+' T='+str(args.margin_temperature)+' negK='+str(args.margin_topk_neg_k) if args.score_mode=='margin' else ''}")

    if args.dataset == 'multi':
        for ds in ['CropDiseases', 'EuroSAT', 'ISIC2018', 'ChestX']:
            args_copy = argparse.Namespace(**vars(args))
            args_copy.dataset = ds
            finetune(args_copy, ds)
    else:
        finetune(args, args.dataset)


if __name__ == '__main__':
    main()
