import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable
import torch.optim
import random
import os

from data.datamgr import SetDataManager
from options.options_clip_lora import parse_args

from utils import *
from lora_utils import *
import torch.nn.functional as F

from datetime import datetime

from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

from loralib.utils import mark_only_lora_as_trainable, apply_lora, get_lora_parameters, save_lora

import os

# ===== CovCLIP 协方差引导抑制 =====
# 以下网络结构与 CovCLIP src/scripts/classifiers.py 中的 Linear 类完全对应：
#   Linear(image_size=512, text_input_size=512, expansion_ratio=4,
#          batch_norm=True, imconditionning=False, target_name='std')

class _CovCLIPStdNet(nn.Module):
    """
    CovCLIP std 网络的独立复刻（仅用于推理，imconditionning=False）。
    state_dict keys: text_net.{0,1}.*, to_out.*
    """
    _DIM    = 512
    _HIDDEN = 512 * 4   # expansion_ratio = 4

    def __init__(self):
        super().__init__()
        d, h = self._DIM, self._HIDDEN
        # text_net: Linear(512→2048) + BN + GELU + Dropout
        self.text_net = nn.Sequential(
            nn.Linear(d, h),
            nn.BatchNorm1d(h),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        # to_out: Linear(2048→512)
        self.to_out = nn.Linear(h, d)

    def forward(self, text):
        # imconditionning=False：仅用文本特征预测 σ
        return self.to_out(self.text_net(text))


def load_covclip_std_net(std_net_path):
    """
    加载预训练 CovCLIP std 网络权重。
    """
    net = _CovCLIPStdNet()
    state = torch.load(std_net_path, map_location='cpu')
    net.load_state_dict(state)
    net.eval()
    return net


def compute_minor_mask(std_net, text_feats, minor_ratio):
    """
    利用 CovCLIP std 网络预测每个特征维度的标准差，挑选 minor_ratio 比例的「次方向」。

    Args:
        std_net    : _CovCLIPStdNet（在 GPU 上，eval 模式）
        text_feats : [n_way, 512] float32，当前 episode 的类别文本特征（已归一化）
        minor_ratio: float，次方向比例（如 0.2）

    Returns:
        minor_mask: [512] bool Tensor（与 std_net 同设备），True 表示次方向
    """
    with torch.no_grad():
        sigma = std_net(text_feats.float())          # [n_way, 512]
        sigma_mean = sigma.abs().mean(dim=0)         # [512]
        k = max(1, int(sigma_mean.shape[0] * minor_ratio))
        _, minor_indices = torch.topk(sigma_mean, k, largest=False)
        minor_mask = torch.zeros(sigma_mean.shape[0], dtype=torch.bool,
                                 device=sigma_mean.device)
        minor_mask[minor_indices] = True
    return minor_mask


def compute_minor_mask_from_variance(variance, minor_ratio):
    """
    variance: [d], lower variance dimensions are treated as minor directions.
    """
    var = variance.float()
    k = max(1, int(var.shape[0] * minor_ratio))
    _, minor_indices = torch.topk(var, k, largest=False)
    minor_mask = torch.zeros(var.shape[0], dtype=torch.bool, device=var.device)
    minor_mask[minor_indices] = True
    return minor_mask


def _feature_cov_eigvals(feats):
    """
    feats: [n, d], returns covariance eigenvalues [d] (ascending).
    """
    x = feats.float()
    x = x - x.mean(dim=0, keepdim=True)
    n = x.shape[0]
    denom = max(1, n - 1)
    cov = (x.t() @ x) / float(denom)
    return torch.linalg.eigvalsh(cov)


def _summarize_spectrum(lambdas, topks=(8, 16, 32), eps=1e-8):
    """
    Returns scalar diagnostics for a non-negative spectrum.
    """
    lam = lambdas.float().clamp_min(eps)
    log_lam = lam.log()
    lam_sorted, _ = torch.sort(lam, descending=True)
    lam_sum = lam_sorted.sum()
    cumsum_ratio = torch.cumsum(lam_sorted, dim=0) / (lam_sum + eps)

    stats = {
        'std_log_lambda': log_lam.std(unbiased=False).item(),
        'log_cond': (lam_sorted[0].log() - lam_sorted[-1].log()).item(),
        'max_median': (lam_sorted[0] / lam.median()).item(),
        'dim_90': int((cumsum_ratio >= 0.9).nonzero(as_tuple=False)[0].item() + 1),
    }
    for k in topks:
        k_eff = min(k, lam_sorted.numel())
        stats[f'evr_top{k}'] = cumsum_ratio[k_eff - 1].item()
    return stats


def _format_spec_stats(tag, stats):
    return (
        f'{tag}: stdlog={stats["std_log_lambda"]:.4f} '
        f'| logcond={stats["log_cond"]:.4f} '
        f'| max/med={stats["max_median"]:.2f} '
        f'| dim90={stats["dim_90"]} '
        f'| evr8={stats["evr_top8"]:.3f} '
        f'| evr16={stats["evr_top16"]:.3f} '
        f'| evr32={stats["evr_top32"]:.3f}'
    )


def _compute_support_pca_basis(feats, energy_ratio=0.9):
    """
    feats: [n, d] normalized support features
    Returns:
        basis: [d, k] principal basis
        complement_basis: [d, d-k] orthogonal complement basis
        stats: dict including selected rank
    """
    x = feats.float()
    x = x - x.mean(dim=0, keepdim=True)
    _, s, vh = torch.linalg.svd(x, full_matrices=True)
    eigvals = (s ** 2) / float(max(1, x.shape[0] - 1))
    spec_stats = _summarize_spectrum(eigvals)
    ratio = torch.cumsum(eigvals, dim=0) / (eigvals.sum() + 1e-8)
    k = int((ratio >= energy_ratio).nonzero(as_tuple=False)[0].item() + 1)
    basis = vh[:k].transpose(0, 1).contiguous()
    complement_basis = vh[k:].transpose(0, 1).contiguous()
    spec_stats['rank_selected'] = k
    spec_stats['energy_ratio'] = energy_ratio
    return basis, complement_basis, spec_stats


def _compute_shortcut_scores(img_feats, minor_mask=None, support_pca_basis=None):
    """
    Returns a per-sample shortcut score.
    - minor-mask mode: energy on selected minor dimensions
    - support-PCA mode: residual energy outside the support principal subspace
    """
    if support_pca_basis is not None:
        proj = img_feats @ support_pca_basis
        recon = proj @ support_pca_basis.transpose(0, 1)
        residual = img_feats - recon
        return residual.pow(2).mean(dim=1)
    if minor_mask is not None:
        return img_feats[:, minor_mask].pow(2).mean(dim=1)
    return None


def _format_query_diag(scores, is_correct):
    correct_scores = scores[is_correct]
    wrong_scores = scores[~is_correct]
    correct_mean = correct_scores.mean().item() if correct_scores.numel() > 0 else float('nan')
    wrong_mean = wrong_scores.mean().item() if wrong_scores.numel() > 0 else float('nan')
    correct_std = correct_scores.std(unbiased=False).item() if correct_scores.numel() > 0 else float('nan')
    wrong_std = wrong_scores.std(unbiased=False).item() if wrong_scores.numel() > 0 else float('nan')
    return (
        f'correct={correct_scores.numel()} mean={correct_mean:.4f} std={correct_std:.4f} '
        f'| wrong={wrong_scores.numel()} mean={wrong_mean:.4f} std={wrong_std:.4f}'
    )


def _corrcoef(x, y):
    x = x.float()
    y = y.float()
    x = x - x.mean()
    y = y - y.mean()
    denom = torch.sqrt((x.pow(2).sum() * y.pow(2).sum()).clamp_min(1e-12))
    if denom.item() == 0:
        return float('nan')
    return (x * y).sum().item() / denom.item()


def _format_margin_diag(scores, margins, is_correct):
    correct_margins = margins[is_correct]
    wrong_margins = margins[~is_correct]
    correct_margin_mean = correct_margins.mean().item() if correct_margins.numel() > 0 else float('nan')
    wrong_margin_mean = wrong_margins.mean().item() if wrong_margins.numel() > 0 else float('nan')
    corr = _corrcoef(scores, margins)
    return (
        f'margin_correct={correct_margin_mean:.4f} '
        f'| margin_wrong={wrong_margin_mean:.4f} '
        f'| corr(score,margin)={corr:.4f}'
    )


def _format_top_risk_dirs(query_feats, is_correct, complement_basis, topk=5):
    if complement_basis is None or complement_basis.numel() == 0:
        return 'no_complement_basis'
    residual_coeff = query_feats @ complement_basis
    residual_energy = residual_coeff.pow(2)
    correct_energy = residual_energy[is_correct]
    wrong_energy = residual_energy[~is_correct]
    if correct_energy.numel() == 0 or wrong_energy.numel() == 0:
        return 'insufficient_correct_or_wrong_samples'

    correct_mean = correct_energy.mean(dim=0)
    wrong_mean = wrong_energy.mean(dim=0)
    risk_gap = wrong_mean - correct_mean

    k = min(topk, risk_gap.numel())
    top_risk_vals, top_risk_idx = torch.topk(risk_gap, k=k, largest=True)
    top_safe_vals, top_safe_idx = torch.topk(risk_gap, k=k, largest=False)

    risk_str = ', '.join(
        [f'{idx.item()}:{val.item():.4f}' for idx, val in zip(top_risk_idx, top_risk_vals)]
    )
    safe_str = ', '.join(
        [f'{idx.item()}:{val.item():.4f}' for idx, val in zip(top_safe_idx, top_safe_vals)]
    )
    return f'top_risk=[{risk_str}] | top_safe=[{safe_str}]'


def forward_return_feats(args, clip_model, classnames, images):
    """
    与 forward() 相同，但额外返回 float32 的归一化图像特征，用于抑制损失计算。

    Returns:
        cosine_similarity: [batch, n_way]
        image_features   : [batch, 512] float32
    """
    template = args.ctx_init
    texts = [template + (classname.replace('_', ' ')) for classname in classnames]
    if args.encoder == 'text' or args.encoder == 'both':
        with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
            texts = clip.tokenize(texts).cuda()
            class_embeddings = clip_model.encode_text(texts)
    else:
        with torch.no_grad():
            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                texts = clip.tokenize(texts).cuda()
                class_embeddings = clip_model.encode_text(texts)
    text_features = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)

    if args.encoder == 'vision' or args.encoder == 'both':
        with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
            image_features = clip_model.encode_image(images)
    else:
        with torch.no_grad():
            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                image_features = clip_model.encode_image(images)
    image_features_norm = image_features / image_features.norm(dim=-1, keepdim=True)

    logit_scale = clip_model.logit_scale.exp()
    cosine_similarity = logit_scale * image_features_norm @ text_features.t()
    # 返回归一化前的原始特征用于 suppress loss（量级 ~10-30，有意义的梯度信号）
    return cosine_similarity, image_features.float()

##### CLIP-LoRA #####

_tokenizer = _Tokenizer()

def load_clip_to_cpu(args):
    backbone_name = args.backbone
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    model = clip.build_model(state_dict or model.state_dict())

    return model

def log(out, log_str):
    out.write(log_str + '\n')
    out.flush()
    print(log_str)

def evaluate(args, clip_model, classnames, images):
    clip_model.eval()
    with torch.no_grad():
        template = args.ctx_init
        texts = [template+(classname.replace('_', ' ')) for classname in classnames]
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            texts = clip.tokenize(texts).cuda()
            class_embeddings = clip_model.encode_text(texts)
        text_features = class_embeddings/class_embeddings.norm(dim=-1, keepdim=True)

    with torch.no_grad():
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            image_features = clip_model.encode_image(images)
        image_features = image_features/image_features.norm(dim=-1, keepdim=True)
                
    logit_scale = clip_model.logit_scale.exp()
    logits = logit_scale * image_features @ text_features.t()
    return logits

def forward(args, clip_model, classnames, images):
    
    template = args.ctx_init
    texts = [template+(classname.replace('_', ' ')) for classname in classnames]
    if args.encoder == 'text' or args.encoder == 'both':
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            texts = clip.tokenize(texts).cuda()
            class_embeddings = clip_model.encode_text(texts)
    else:
        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                texts = clip.tokenize(texts).cuda()
                class_embeddings = clip_model.encode_text(texts)
    text_features = class_embeddings/class_embeddings.norm(dim=-1, keepdim=True)
    
    if args.encoder == 'vision' or args.encoder == 'both':
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            image_features = clip_model.encode_image(images)
    else:
        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                image_features = clip_model.encode_image(images)
    image_features = image_features/image_features.norm(dim=-1, keepdim=True)
                
    logit_scale = clip_model.logit_scale.exp()
    cosine_similarity = logit_scale * image_features @ text_features.t()

    return cosine_similarity

def finetune(args, dataset):
    
    current_time = datetime.now()
    time_str = current_time.strftime("%Y-%m-%d %H:%M:%S")
    out_file = 'output/log/'+dataset + '/lora/'
    if os.path.exists(out_file):
        out_file = out_file + time_str+'.txt'
        out = open(out_file, 'a')
    else:
        os.makedirs('output/log/'+dataset + '/lora')
        out_file = out_file + time_str+'.txt'
        out = open(out_file, 'a')
    
    n_way = args.test_n_way
    n_support = args.n_shot
    n_query = 15

    total_num = 0
    iter_num = 100 if args.n_shot == 1 else 400
    acc_all = []

    image_size = 224
    split = args.split
    loadfile = os.path.join(args.data_path, dataset, split + '.json')
    datamgr = SetDataManager(image_size, n_way, n_support, n_query, n_eposide = iter_num)
    data_loader = datamgr.get_data_loader(loadfile, aug = args.aug)

    # ===== 加载 CovCLIP std 网络（整个 dataset 只加载一次）=====
    covclip_std_net = None
    if args.covclip_std_net:
        covclip_std_net = load_covclip_std_net(args.covclip_std_net).cuda()
        print(f'[CovCLIP] std net loaded from: {args.covclip_std_net}')
        print(f'[CovCLIP] suppress_alpha={args.suppress_alpha}, minor_ratio={args.minor_ratio}')
        print(
            f'[CovCLIP] gate_min_logstd={args.covclip_gate_min_logstd}, '
            f'gate_use_ema={args.covclip_gate_use_ema}, diag_ema={args.covclip_diag_ema}'
        )
        print(
            f'[CovCLIP] mix_support={args.covclip_mix_support}, '
            f'mix_gamma={args.covclip_mix_gamma}'
        )
        print(
            f'[CovCLIP] use_support_pca={args.covclip_use_support_pca}, '
            f'support_pca_energy={args.covclip_support_pca_energy}'
        )
        print(f'[CovCLIP] query_diag={args.covclip_query_diag}')

    if dataset == "CropDiseases":
        label_names=["Apple___Apple_scab",
                    "Apple___Black_rot",
                    "Apple___Cedar_apple_rust",
                    "Apple___healthy",
                    "Blueberry___healthy",
                    "Cherry_(including_sour)___Powdery_mildew",
                    "Cherry_(including_sour)___healthy",
                    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
                    "Corn_(maize)___Common_rust_",
                    "Corn_(maize)___Northern_Leaf_Blight",
                    "Corn_(maize)___healthy",
                    "Grape___Black_rot",
                    "Grape___Esca_(Black_Measles)",
                    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
                    "Grape___healthy",
                    "Orange___Haunglongbing_(Citrus_greening)",
                    "Peach___Bacterial_spot",
                    "Peach___healthy",
                    "Pepper,_bell___Bacterial_spot",
                    "Pepper,_bell___healthy",
                    "Potato___Early_blight",
                    "Potato___Late_blight",
                    "Potato___healthy",
                    "Raspberry___healthy",
                    "Soybean___healthy",
                    "Squash___Powdery_mildew",
                    "Strawberry___Leaf_scorch",
                    "Strawberry___healthy",
                    "Tomato___Bacterial_spot",
                    "Tomato___Early_blight",
                    "Tomato___Late_blight",
                    "Tomato___Leaf_Mold",
                    "Tomato___Septoria_leaf_spot",
                    "Tomato___Spider_mites Two-spotted_spider_mite",
                    "Tomato___Target_Spot",
                    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
                    "Tomato___Tomato_mosaic_virus",
                    "Tomato___healthy"]
    elif dataset == "EuroSAT":
        label_names=["Annual Crop Land",
                    "Forest",
                    "Herbaceous Vegetation Land",
                    "Highway or Road",
                    "Industrial Buildings",
                    "Pasture Land",
                    "Permanent Crop Land",
                    "Residential Buildings",
                    "River",
                    "Sea or Lake",]
    elif dataset == "ISIC":
        label_names=["Melanoma",
                     "Melanocytic Nevus",
                     "Basal Cell Carcinoma",
                     "Actinic Keratosis",
                     "Benign Keratosis",
                     "Dermatofibroma",
                     "Vascular Lesion"]
    elif dataset == "ChestX":
        label_names=["Atelectasis",
                     "Cardiomegaly",
                     "Effusion",
                     "Infiltration",
                     "Mass",
                     "Nodule",
                     "Pneumothorax"]

    # classname_file = args.data_path + "/" + dataset + "/classname.txt"
    # label_names = []
    # for name in open(classname_file):
    #     label_names.append(name)

    ema_text_stdlog = None
    gate_on_acc = []
    gate_off_acc = []

    for i, (x, y) in enumerate(data_loader):

        idxs = [row[0].item() for row in y]
        batch_classnames = [label_names[idx] for idx in idxs]
        
        model = load_clip_to_cpu(args)
        list_lora_layers = apply_lora(args, model) # 添加lora层
        mark_only_lora_as_trainable(model) # 仅lora参数可训练
        
        total_epoch = args.total_epoch
        batch_size = 9999 # use all support samples in each step

        params = get_lora_parameters(model)
        optimizer = torch.optim.AdamW(#[
                                    #   {'params':visual_params, 'lr':2e-4},
                                    #    {'params':text_params, 'lr':0.2}
                                    #],
                                    params,
                                    #weight_decay=1e-2, 
                                    #betas=(0.9, 0.999), 
                                    lr=args.lr)
        model = model.cuda()
        
        ##### few shot data #####
        n_query = x.size(1) - n_support
        x = x.cuda()
        x_var = Variable(x)

        support_size = n_way * n_support 
       
        # [0,0,0,0,0,1,1,1,1,1,2,2,2,2,2,3,3,3,3,3,4,4,4,4,4]
        y_a_i = Variable(torch.from_numpy(np.repeat(range(n_way), n_support))).cuda() 
        x_b_i = x_var[:, n_support:,:,:,:].contiguous().view(n_way* n_query, *x.size()[2:])
        x_a_i = x_var[:,:n_support,:,:,:].contiguous().view(n_way* n_support, *x.size()[2:]) # (25, 3, 224, 224)

        # ===== 预计算本 episode 的 minor_mask =====
        minor_mask = None
        support_pca_basis = None
        support_pca_complement_basis = None
        episode_gate = 1.0
        if covclip_std_net is not None:
            with torch.no_grad():
                # 当前 episode 类别的文本特征
                ep_texts = [args.ctx_init + cn.replace('_', ' ') for cn in batch_classnames]
                ep_tokens = clip.tokenize(ep_texts).cuda()
                with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                    ep_text_feats = model.encode_text(ep_tokens)   # [n_way, 512]
                ep_text_feats = ep_text_feats.float()
                ep_text_feats = ep_text_feats / ep_text_feats.norm(dim=-1, keepdim=True)
                # 通过 std_net 预测每维度 σ，选出次方向掩码（仅用文本，imconditionning=False）
                with torch.no_grad():
                    _sigma = covclip_std_net(ep_text_feats.float())          # [n_way, 512]
                    _sigma_mean = _sigma.abs().mean(dim=0)                   # [512]

                # --- step1: text/support spectrum diagnostics ---
                lambda_text = (_sigma_mean ** 2).clamp_min(1e-8)
                text_stats = _summarize_spectrum(lambda_text)

                with torch.no_grad():
                    with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                        support_feats = model.encode_image(x_a_i)             # [n_way*n_shot, 512]
                    support_feats = support_feats.float()
                    support_feats = support_feats / support_feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    support_var = support_feats.var(
                        dim=0,
                        unbiased=(support_feats.shape[0] > 1)
                    ).clamp_min(1e-8)
                    lambda_support = _feature_cov_eigvals(support_feats).clamp_min(1e-8)
                    support_stats = _summarize_spectrum(lambda_support)
                    if args.covclip_use_support_pca:
                        support_pca_basis, support_pca_complement_basis, support_pca_stats = _compute_support_pca_basis(
                            support_feats, args.covclip_support_pca_energy
                        )
                    else:
                        support_pca_stats = None

                var_for_mask = lambda_text
                if args.covclip_mix_support:
                    mix_gamma = float(np.clip(args.covclip_mix_gamma, 0.0, 1.0))
                    var_for_mask = ((1.0 - mix_gamma) * lambda_text + mix_gamma * support_var).clamp_min(1e-8)
                    mix_stats = _summarize_spectrum(var_for_mask)
                else:
                    mix_stats = None

                current_stdlog = text_stats['std_log_lambda']
                if args.covclip_gate_use_ema:
                    if ema_text_stdlog is None:
                        ema_text_stdlog = current_stdlog
                    else:
                        ema_text_stdlog = args.covclip_diag_ema * ema_text_stdlog + (1.0 - args.covclip_diag_ema) * current_stdlog
                    gate_source = ema_text_stdlog
                else:
                    gate_source = current_stdlog
                episode_gate = float(gate_source >= args.covclip_gate_min_logstd)

                if args.covclip_use_support_pca:
                    k = support_pca_basis.shape[1]
                    print(f'[CovCLIP ep={i}] support_pca_rank={k} '
                          f'| support_pca_energy={args.covclip_support_pca_energy:.3f} '
                          f'| classes={batch_classnames}')
                else:
                    minor_mask = compute_minor_mask_from_variance(var_for_mask, args.minor_ratio)
                    # --- episode 级日志：minor mask 统计 ---
                    _n_minor = minor_mask.sum().item()
                    _var_minor = var_for_mask[minor_mask].sqrt()
                    _var_major = var_for_mask[~minor_mask].sqrt()
                    print(f'[CovCLIP ep={i}] minor_dims={_n_minor} '
                          f'| σ_minor={_var_minor.mean():.4f}±{_var_minor.std():.4f} '
                          f'| σ_major={_var_major.mean():.4f}±{_var_major.std():.4f} '
                          f'| classes={batch_classnames}')
                print(f'[CovCLIP ep={i}] {_format_spec_stats("text", text_stats)}')
                print(f'[CovCLIP ep={i}] {_format_spec_stats("support", support_stats)}')
                if mix_stats is not None:
                    print(f'[CovCLIP ep={i}] {_format_spec_stats("mix", mix_stats)}')
                if support_pca_stats is not None:
                    print(
                        f'[CovCLIP ep={i}] support_pca: rank={support_pca_stats["rank_selected"]} '
                        f'| energy={support_pca_stats["energy_ratio"]:.3f}'
                    )
                print(
                    f'[CovCLIP ep={i}] gate_source_stdlog={gate_source:.4f} '
                    f'| gate={int(episode_gate)} | threshold={args.covclip_gate_min_logstd:.4f}'
                )

        epoch_loss = []
        ep_loss_ce  = []   # 记录每步 CE loss
        ep_loss_sup = []   # 记录每步 suppress loss
        for epoch in range(total_epoch):
            rand_id = np.random.permutation(support_size)

            for j in range(0, support_size, batch_size):
                optimizer.zero_grad()
                selected_id = torch.from_numpy(rand_id[j: min(j+batch_size, support_size)]).cuda()

                z_batch = x_a_i[selected_id]
                y_batch = y_a_i[selected_id]

                # ===== 前向传播 =====
                if support_pca_basis is not None and episode_gate > 0.5:
                    logits, img_feats = forward_return_feats(args, model, batch_classnames, z_batch)
                    loss_ce = F.cross_entropy(logits, y_batch)
                    proj = img_feats @ support_pca_basis
                    recon = proj @ support_pca_basis.transpose(0, 1)
                    residual = img_feats - recon
                    loss_suppress = (residual ** 2).mean()
                    loss = loss_ce + args.suppress_alpha * loss_suppress
                    ep_loss_ce.append(loss_ce.item())
                    ep_loss_sup.append(loss_suppress.item())
                elif minor_mask is not None and episode_gate > 0.5:
                    # 需要图像特征以计算抑制损失
                    logits, img_feats = forward_return_feats(args, model, batch_classnames, z_batch)
                    loss_ce = F.cross_entropy(logits, y_batch)
                    # L_suppress = mean(z_v[minor_dims]^2)  —— 惩罚次方向上的能量
                    z_minor = img_feats[:, minor_mask]       # [batch, k_minor]
                    loss_suppress = (z_minor ** 2).mean()
                    loss = loss_ce + args.suppress_alpha * loss_suppress
                    ep_loss_ce.append(loss_ce.item())
                    ep_loss_sup.append(loss_suppress.item())
                else:
                    logits = forward(args, model, batch_classnames, z_batch)
                    loss_ce = F.cross_entropy(logits, y_batch)
                    loss = loss_ce

                epoch_loss.append(loss.cpu().detach().numpy())
                loss.backward()
                optimizer.step()

        # --- episode 结束：loss 分解汇总 ---
        if ep_loss_ce:
            print(f'[CovCLIP ep={i}] loss_ce={np.mean(ep_loss_ce):.4f} '
                  f'| loss_sup={np.mean(ep_loss_sup):.4f} '
                  f'| weighted_sup={args.suppress_alpha * np.mean(ep_loss_sup):.4f} '
                  f'| total={np.mean(epoch_loss):.4f}')

        if args.save_lora:
            save_lora(args, list_lora_layers)
        
        output = evaluate(args, model, batch_classnames, x_b_i.cuda())
        # [0,0,0,....,1,1,1,......4,4,4,...]
        y_query = np.repeat(range(n_way), n_query)
        topk_scores, topk_labels = output.data.topk(1, 1, True, True)
        topk_ind = topk_labels.cpu().numpy()
        
        log_str = dataset + ' iteration %d/%d :'%(i, iter_num)

        top1_correct = np.sum(topk_ind[:,0] == y_query)
        correct_this, count_this = float(top1_correct), len(y_query)
        acc_all.append((correct_this/ count_this *100))
        
        acc_all_np = np.asarray(acc_all)
        log_str = log_str + ' Query Acc = %4.2f, Avg Acc = %4.2f%% +- %4.2f%%' % (
            correct_this / count_this * 100,
            np.mean(acc_all_np),
            1.96 * np.std(acc_all_np) / np.sqrt(len(acc_all_np)))
        log(out, log_str)

        if args.covclip_query_diag and covclip_std_net is not None and (support_pca_basis is not None or minor_mask is not None):
            with torch.no_grad():
                _, query_feats = forward_return_feats(args, model, batch_classnames, x_b_i.cuda())
                query_scores = _compute_shortcut_scores(
                    query_feats,
                    minor_mask=minor_mask,
                    support_pca_basis=support_pca_basis
                )
                query_correct = torch.from_numpy(topk_ind[:, 0] == y_query).to(query_scores.device)
                top2_scores, _ = output.data.topk(2, 1, True, True)
                query_margins = (top2_scores[:, 0] - top2_scores[:, 1]).float()
                print(f'[CovCLIP query-diag ep={i}] {_format_query_diag(query_scores, query_correct)}')
                print(f'[CovCLIP margin-diag ep={i}] {_format_margin_diag(query_scores, query_margins, query_correct)}')
                if support_pca_basis is not None:
                    print(
                        f'[CovCLIP risk-dirs ep={i}] '
                        f'{_format_top_risk_dirs(query_feats, query_correct, support_pca_complement_basis)}'
                    )

        if covclip_std_net is not None:
            if episode_gate > 0.5:
                gate_on_acc.append(correct_this / count_this * 100.0)
            else:
                gate_off_acc.append(correct_this / count_this * 100.0)
            gate_on_mean = np.mean(gate_on_acc) if gate_on_acc else float('nan')
            gate_off_mean = np.mean(gate_off_acc) if gate_off_acc else float('nan')
            print(
                f'[CovCLIP gate-bucket] on={len(gate_on_acc)} mean={gate_on_mean:.2f} '
                f'| off={len(gate_off_acc)} mean={gate_off_mean:.2f}'
            )

        
        if total_num % 100 == 0:
            acc_all_np = np.asarray(acc_all)
            acc_mean = np.mean(acc_all_np)
            acc_std = np.std(acc_all_np)
            print(dataset, '|', total_num, '/', iter_num, ' Acc = %4.2f%% +- %4.2f%%' %(acc_mean, 1.96 * acc_std/np.sqrt(total_num+1)))

        total_num = total_num + 1
        ####################

    acc_all = np.asarray(acc_all)
    acc_mean = np.mean(acc_all)
    acc_std = np.std(acc_all)
    log_str = dataset + ' %d Test Acc = %4.2f%% +- %4.2f%%' %(iter_num,  acc_mean, 1.96* acc_std/np.sqrt(iter_num))
    log(out, log_str)

# --- main ---
if __name__ == '__main__':

    # parse argument
    params = parse_args('test')
    
    seed = params.seed
    print("set seed = %d" % seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    print('FineTune! {} shots on {} dataset'.format(params.n_shot, params.dataset))

    if(params.dataset == 'multi'):
        all_dataset = ['CropDiseases', 'EuroSAT', 'ISIC2018', 'ChestX']#, 'cub', 'cars', 'places', 'plantae']
        # all_dataset = ['cub', 'cars', 'places', 'plantae']
        for test_dataset in all_dataset:
            params.dataset = test_dataset
            acc = finetune(params, test_dataset)

    else:
        acc = finetune(params, params.dataset)
