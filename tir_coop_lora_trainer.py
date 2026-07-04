"""
TIR-CoOp-LoRA: CoOp + LoRA-Vision + TIR (margin + sum).

From-scratch implementation following paper
"Addressing Exacerbated Attention Sink for Source-Free Cross-Domain
Few-Shot Learning" (arXiv:2605.25799v1) plus the prior-art CoOp +
three-way LR training recipe. The earlier margin_softplus +1.7pp lift
(ses_12c84c1a0ffe: margin_softplus 52.40 vs sum 50.67 on ISIC 20 iter)
required CoOp + three-way LR; the plain-LoRA version of this project
(`tir_lora_trainer.py`) cannot reproduce it because CoOp's learnable
context tokens make the per-class text embedding actually differ across
classes, which is what makes the top1-topk_neg margin a usable signal.

Three-way LR groups (mirroring `tir_coop_lora_trainer.py` original):
  - LoRA + TIR : AdamW lr=lora_lr (default 2e-4)
  - CoOp ctx  : SGD    lr=coop_lr (default 2e-3) momentum=0.9 wd=5e-4
  - (none else should be trainable after filtering)

Score modes match `tir_lora_trainer.py`:
  - sum          : paper Eq.5 (Sum count, then 1 - beta*(Sum-alpha))
  - margin       : top1-topk_neg margin + weight_map
                   (linear / sigmoid / softplus / relu_norm / exp_norm)

Backbone: CLIP ViT-B/16. W_p = frozen `clip.visual.proj` (Eq.1). LN =
frozen `clip.visual.ln_post` affine (Eq.1). 100 epochs per episode.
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

from data.datamgr import SetDataManager
from loralib.layers import PlainMultiheadAttentionLoRA
from loralib.utils import (
    INDEX_POSITIONS_VISION,
    apply_lora,
    get_lora_parameters,
    mark_only_lora_as_trainable,
)
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

from clip import clip


_tokenizer = _Tokenizer()


# ---------------------------------------------------------------------------
# Text encoder (bypasses magicked ResidualAttentionBlock)
# ---------------------------------------------------------------------------
class _CleanTextEncoder(nn.Module):
    """Vanilla text encoder that skips the magicked ResidualAttentionBlock."""

    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype
        self.attn_mask = self.transformer.resblocks[0].attn_mask

    def forward(self, prompts, tokenized):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)
        for block in self.transformer.resblocks:
            h = block.ln_1(x)
            attn_mask = self.attn_mask.to(dtype=h.dtype, device=h.device) \
                if self.attn_mask is not None else None
            attn_out, _ = block.attn(h, h, h, need_weights=False, attn_mask=attn_mask)
            x = x + attn_out
            x = x + block.mlp(block.ln_2(x))
        x = x.permute(1, 0, 2)
        x = self.ln_final(x).type(self.dtype)
        return x[torch.arange(x.shape[0]), tokenized.argmax(dim=-1)] @ self.text_projection


# ---------------------------------------------------------------------------
# CoOp-style PromptLearner
# ---------------------------------------------------------------------------
class PromptLearner(nn.Module):
    """Standard CoOp: learnable ctx vectors prepended to class names."""

    def __init__(self, classnames, clip_model, n_ctx: int = 4,
                 ctx_init: str = "a photo of a"):
        super().__init__()
        n_cls = len(classnames)
        ctx_dim = clip_model.ln_final.weight.shape[0]
        clip_imsize = clip_model.visual.input_resolution

        if ctx_init:
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = len(ctx_init.split(" "))
            prompt = clip.tokenize(ctx_init).to(clip_model.token_embedding.weight.device)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(clip_model.dtype)
            ctx_vectors = embedding[0, 1: 1 + n_ctx, :]
            prompt_prefix = ctx_init
        else:
            ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=clip_model.dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        self.ctx = nn.Parameter(ctx_vectors.detach().clone())

        classnames = [name.replace("_", " ") for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]
        tokenized_prompts = torch.cat(
            [clip.tokenize(p) for p in prompts]
        ).to(clip_model.token_embedding.weight.device)

        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(clip_model.dtype)

        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])
        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts
        self.class_token_position = "end"

    def forward(self):
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)
        prompts = torch.cat([self.token_prefix, ctx, self.token_suffix], dim=1)
        return prompts


# ---------------------------------------------------------------------------
# TIR module (same paper-faithful + margin spec as tir_lora_trainer.py)
# ---------------------------------------------------------------------------
class TokenImportanceRecalibration(nn.Module):
    """Per-token re-weighting. score_mode in {'sum', 'margin'}."""

    def __init__(self, visual_dim, text_dim, wp_weight, ln_weight=None,
                 ln_bias=None, alpha=3.0, beta=0.5, score_mode='sum',
                 margin_temperature=1.0, margin_topk_neg_k=1,
                 weight_map='linear'):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.score_mode = score_mode
        self.margin_temperature = float(margin_temperature)
        self.margin_topk_neg_k = int(margin_topk_neg_k)
        self.weight_map = weight_map
        self.visual_dim = visual_dim
        if ln_weight is None or ln_bias is None:
            self._ln_weight = nn.Parameter(torch.ones(visual_dim), requires_grad=False)
            self._ln_bias = nn.Parameter(torch.zeros(visual_dim), requires_grad=False)
        else:
            self._ln_weight = nn.Parameter(ln_weight.detach().clone(), requires_grad=False)
            self._ln_bias = nn.Parameter(ln_bias.detach().clone(), requires_grad=False)
        self.register_buffer('proj_weight', wp_weight.detach().clone())

    def forward(self, visual_tokens, text_feats, k_ratio=0.3, temper_ratio=1.0):
        B, M, D_v = visual_tokens.shape
        K, D_t = text_feats.shape

        v = F.layer_norm(visual_tokens, normalized_shape=(self.visual_dim,),
                         weight=self._ln_weight, bias=self._ln_bias)
        v = torch.matmul(v, self.proj_weight)               # [B, M, D_t]
        v_n = F.normalize(v, dim=-1)
        t_n = F.normalize(text_feats, dim=-1)
        sim = torch.matmul(v_n, t_n.transpose(0, 1))         # [B, M, K]
        if temper_ratio != 1.0:
            sim = sim / temper_ratio

        if self.score_mode == 'sum':
            k = max(1, int(round(M * k_ratio)))
            topk_vals, topk_idx = sim.topk(k=k, dim=1)
            sum_scores = torch.zeros(B, M, device=visual_tokens.device,
                                     dtype=visual_tokens.dtype)
            sum_scores.scatter_add_(
                1,
                topk_idx.reshape(B, K * k),
                torch.ones(B, K * k, device=visual_tokens.device,
                           dtype=visual_tokens.dtype),
            )
            w = torch.where(
                sum_scores > 0,
                1.0 - self.beta * (sum_scores - self.alpha),
                torch.ones_like(sum_scores),
            )
            weighted = w.unsqueeze(-1) * visual_tokens
            return weighted, sum_scores

        if self.score_mode == 'margin':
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
                weights = torch.ones(B, M, dtype=m.dtype, device=visual_tokens.device)
                mask = m > 0
                weights[mask] = 1.0 - self.beta * (m[mask] - self.alpha)
                w = weights

            w = w.to(sim.dtype)
            weighted = w.unsqueeze(-1) * visual_tokens
            return weighted, raw_margin

        raise ValueError(f"Unknown score_mode: {self.score_mode}")


# ---------------------------------------------------------------------------
# TIR-augmented visual encoder
# ---------------------------------------------------------------------------
class TIRVisualEncoder(nn.Module):
    def __init__(self, base_visual, text_dim, tir_layers=(8, 10),
                 alpha=3.0, beta=0.5, k_ratio=0.3, wp_weight=None,
                 ln_weight=None, ln_bias=None, temper_ratio=1.0,
                 score_mode='sum', margin_temperature=1.0,
                 margin_topk_neg_k=1, weight_map='linear'):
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
            weight_map=weight_map,
        )

    def forward(self, image, text_feats_norm, params=None):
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
            x = x.permute(1, 0, 2)

            dummy = type('_P', (), {
                'aux_container': {},
                'aux_param': 9999,
                'aux_param2': 9999,
                'text_attn_drop_rate': 0.0,
                'visual_attn_drop_rate': 0.0,
            })()

            for i, block in enumerate(v.transformer.resblocks):
                dummy.aux_container['visual_block_id'] = i
                # Vanilla visual forward — bypasses magicked `block(x, True, dummy)`
                # so unwrapped blocks (e.g. when position != 'all') don't break on
                # the `params=` kwarg that the magicked path forwards to attention.
                x_n = block.ln_1(x)
                if isinstance(block.attn, PlainMultiheadAttentionLoRA):
                    attn_out, _ = block.attn(x_n, x_n, x_n, need_weights=False,
                                            attn_mask=None, params=dummy)
                else:
                    attn_out, _ = block.attn(x_n, x_n, x_n, need_weights=False,
                                            attn_mask=None)
                x = x + attn_out
                x = x + block.mlp(block.ln_2(x))

                if i in self.tir_layers and text_feats_norm is not None:
                    x_nld = x.permute(1, 0, 2).contiguous()
                    cls_tok = x_nld[:, :1, :]
                    patch_tok = x_nld[:, 1:, :]
                    patch_tok, _ = self.tir(patch_tok, text_feats_norm,
                                            self.k_ratio, self.temper_ratio)
                    x_nld = torch.cat([cls_tok, patch_tok], dim=1)
                    x = x_nld.permute(1, 0, 2)

            x = x.permute(1, 0, 2)
            x = v.ln_post(x[:, 0, :])
            if v.proj is not None:
                x = x @ v.proj
        return x


# ---------------------------------------------------------------------------
# CustomCLIP wrapping PromptLearner + TextEncoder + TIRVisionTransformer
# ---------------------------------------------------------------------------
class CustomCLIP(nn.Module):
    def __init__(self, classnames, clip_model, args, params):
        super().__init__()
        self.prompt_learner = PromptLearner(classnames, clip_model,
                                            n_ctx=args.n_ctx,
                                            ctx_init=args.ctx_init)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.image_encoder = TIRVisualEncoder(
            clip_model.visual, text_dim=512,
            tir_layers=tuple(int(s) for s in args.tir_layers.split(',')),
            alpha=args.tir_alpha, beta=args.tir_beta,
            k_ratio=args.tir_k_ratio,
            wp_weight=clip_model.visual.proj.data,
            ln_weight=clip_model.visual.ln_post.weight.data,
            ln_bias=clip_model.visual.ln_post.bias.data,
            temper_ratio=args.temper_ratio,
            score_mode=args.score_mode,
            margin_temperature=args.margin_temperature,
            margin_topk_neg_k=args.margin_topk_neg_k,
            weight_map=args.weight_map,
        )
        self.text_encoder = _CleanTextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype

    def forward(self, image, params=None):
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            prompts = self.prompt_learner()
            tokenized_prompts = self.tokenized_prompts
            text_features = self.text_encoder(
                prompts, tokenized_prompts)
            image_features = self.image_encoder(image, text_features, params)

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        # Mirror coop_lora_trainer.py: hardcoded 4/2 (CLIP learned ~100 makes fp16
        # training unstable in the magicked-text-encoder path).
        logit_scale = 4.0
        logits = logit_scale * image_features @ text_features.t()
        return logits


# ---------------------------------------------------------------------------
# CLIP loader
# ---------------------------------------------------------------------------
def load_clip_to_cpu(args):
    url = clip._MODELS[args.backbone]
    model_path = clip._download(url)
    try:
        model = torch.jit.load(model_path, map_location='cpu').eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location='cpu')
    return clip.build_model(state_dict or model.state_dict())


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


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def finetune(args, dataset):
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

    for ep, (x, y) in enumerate(loader):
        idxs = [row[0].item() for row in y]
        cur_classes = [label_names[i] for i in idxs]

        # Fresh CLIP per episode
        clip_model = load_clip_to_cpu(args)
        list_lora = apply_lora(args, clip_model)
        mark_only_lora_as_trainable(clip_model)
        clip_model = clip_model.cuda()

        # Build CustomCLIP AFTER apply_lora (memory directive D9)
        # CustomCLIP runs tokenization + ctx embedding which need GPU.
        clip_model = clip_model.cuda()
        # Dummy params holder for compatibility with CustomCLIP signature
        class _Params:
            aux_container = {}
            aux_param = 9999
        params = _Params()
        model = CustomCLIP(cur_classes, clip_model, args, params).cuda()

        # Filter params into 3 groups
        coop_params, lora_params, tir_params, other_params = [], [], [], []
        for name, param in model.named_parameters():
            if "prompt_learner" in name:
                coop_params.append(param)
            elif "lora_" in name:
                lora_params.append(param)
            elif "tir." in name or name.startswith("image_encoder.tir"):
                tir_params.append(param)
            else:
                other_params.append(param)

        # Make sure everything not in the three groups is frozen (we only
        # have a small number of trainable params after the CoOp+LoRA+TIR
        # gating). Other params should be empty, but guard for safety.
        for p in other_params:
            p.requires_grad = False

        # 3-way optimizers (mirrors `tir_coop_lora_trainer.py` original)
        lora_optimizer = torch.optim.AdamW(
            lora_params + tir_params, lr=args.lora_lr)
        coop_optimizer = torch.optim.SGD(
            coop_params, lr=args.coop_lr, momentum=0.9, weight_decay=5e-4)

        n_query = x.size(1) - n_support
        x = x.cuda()
        x_var = Variable(x)
        sup_size = n_way * n_support
        y_a_i = Variable(torch.from_numpy(np.repeat(range(n_way), n_support))).cuda()
        x_a_i = x_var[:, :n_support].contiguous().view(n_way * n_support, *x.size()[2:])
        x_b_i = x_var[:, n_support:].contiguous().view(n_way * n_query, *x.size()[2:])

        model.train()
        bs = max(1, min(args.mini_batch_size, sup_size))
        for _ in range(args.total_epoch):
            order = np.random.permutation(sup_size)
            for j in range(0, sup_size, bs):
                sel = torch.from_numpy(order[j: j + bs]).cuda()
                z = x_a_i[sel]
                yt = y_a_i[sel]
                lora_optimizer.zero_grad()
                coop_optimizer.zero_grad()
                logits = model(z)
                loss = F.cross_entropy(logits, yt)
                loss.backward()
                lora_optimizer.step()
                coop_optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(x_b_i)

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
    print(f"{dataset} TIR-CoOp-LoRA {iter_num} Test Acc = {m:.2f}% +- {ci:.2f}%")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('-dataset', default='multi')
    p.add_argument('-data_path', default='/home/yxz/cdfsl_dataset', type=str)
    p.add_argument('-split', default='novel', type=str)
    p.add_argument('-test_n_way', default=5, type=int)
    p.add_argument('-n_shot', default=5, type=int)
    p.add_argument('-n_query', default=75, type=int)
    p.add_argument('-aug', action='store_true')

    # LoRA
    p.add_argument('-backbone', default='ViT-B/16', type=str)
    p.add_argument('-encoder', default='vision', choices=['vision', 'text', 'both'])
    p.add_argument('-position', default='all', type=str)
    p.add_argument('-params', nargs='+', default=['q', 'k', 'v'])
    p.add_argument('-r', default=16, type=int)
    p.add_argument('-alpha', default=8, type=int)
    p.add_argument('-dropout_rate', default=0.25, type=float)
    p.add_argument('-weight_decay', default=0.0, type=float)
    p.add_argument('-cosine_lr', action='store_true')
    p.add_argument('-use_amp', action='store_true')
    p.add_argument('-transform_kind', default='default',
                   choices=['default', 'clip_lora'])

    # Optim
    p.add_argument('-seed', default=1, type=int)
    p.add_argument('-total_epoch', default=100, type=int)
    p.add_argument('-test_iter_num', default=400, type=int)
    p.add_argument('-mini_batch_size', default=4, type=int)
    p.add_argument('-ctx_init', default='a photo of a', type=str)
    p.add_argument('-n_ctx', default=4, type=int)

    # 3-way LR
    p.add_argument('-lora_lr', default=2e-4, type=float)
    p.add_argument('-coop_lr', default=2e-3, type=float)
    p.add_argument('-base_lr', default=1e-3, type=float)

    # TIR
    p.add_argument('-tir_alpha', default=3.0, type=float)
    p.add_argument('-tir_beta', default=0.5, type=float)
    p.add_argument('-tir_k_ratio', default=0.3, type=float)
    p.add_argument('-temper_ratio', default=1.0, type=float)
    p.add_argument('-tir_layers', default='8,10', type=str)

    # Margin
    p.add_argument('-score_mode', default='sum',
                   choices=['sum', 'margin'])
    p.add_argument('-weight_map', default='linear',
                   choices=['linear', 'sigmoid', 'softplus', 'relu_norm', 'exp_norm'])
    p.add_argument('-margin_temperature', default=1.0, type=float)
    p.add_argument('-margin_topk_neg_k', default=1, type=int)
    return p.parse_args()


def main():
    args = parse_args()
    seed = args.seed
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"set seed = {seed}")
    print(f"TIR-CoOp-LoRA | {args.n_shot}-shot on {args.dataset} | "
          f"score_mode={args.score_mode} "
          f"alpha={args.tir_alpha} beta={args.tir_beta} "
          f"k={args.tir_k_ratio} layers={args.tir_layers} "
          f"lora_lr={args.lora_lr} coop_lr={args.coop_lr} base_lr={args.base_lr} "
          f"n_ctx={args.n_ctx}"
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