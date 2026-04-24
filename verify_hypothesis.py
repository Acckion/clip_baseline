"""
验证"次方向=捷径"假设
======================
核心问题：std net 预测 σ 小的维度（次方向），在 EuroSAT 目标域图像上
是否真的有更大的类内视觉方差？

假设成立 → σ_text 与 visual_var 正相关（text 认为重要的维度视觉上也重要）
假设不成立 → 两者无关或负相关，说明 suppress 方向选错了

运行方式：
    cd /media/data2/fbh/CovCLIP/clip_baseline
    CUDA_VISIBLE_DEVICES=0 /media/data1/miniconda3/envs/papytorch/bin/python verify_hypothesis.py
"""

import os, sys, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── 路径配置 ──────────────────────────────────────────────
STD_NET_PATH = (
    '/media/data2/fbh/CovCLIP/src/scripts/logs/indomain/semanticfs_imagenet/'
    'clip_b16_semanticfs_imagenet_train_features/'
    'clip_b16_class_labels_cross_modal_handcrafted_with_tokensFalse_list/std/'
    'net_linear-lr_0.001-endlr_1.0-wd_0.01-bs_128-epochs_50-momentum_0.9-'
    'optimizer_adamw-scheduler_cosine-batchnorm_True-seed_1/std.pth'
)
NOVEL_JSON   = '/media/data2/fbh/cdfsl_dataset/EuroSAT/novel.json'
OUT_DIR      = './output'
N_PER_CLASS  = 100   # 每类取多少张图
MINOR_RATIO  = 0.2   # 次方向比例
DEVICE       = 'cuda'
CTX          = 'a photo of a '

EUROSAT_LABELS = [
    "Annual Crop Land",
    "Forest",
    "Herbaceous Vegetation Land",
    "Highway or Road",
    "Industrial Buildings",
    "Pasture Land",
    "Permanent Crop Land",
    "Residential Buildings",
    "River",
    "Sea or Lake",
]

# ── 复用 lora_trainer.py 中的 _CovCLIPStdNet ──────────────
class _CovCLIPStdNet(nn.Module):
    _DIM    = 512
    _HIDDEN = 512 * 4
    def __init__(self):
        super().__init__()
        d, h = self._DIM, self._HIDDEN
        self.text_net = nn.Sequential(
            nn.Linear(d, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(0.1),
        )
        self.to_out = nn.Linear(h, d)
    def forward(self, text):
        return self.to_out(self.text_net(text))

def load_std_net(path):
    net = _CovCLIPStdNet()
    net.load_state_dict(torch.load(path, map_location='cpu'))
    net.eval()
    return net.to(DEVICE)

# ── CLIP 模型加载（用 openai 原版 clip，避免项目魔改版的 params 干扰）──
# 注意：把项目的 clip 子目录从 sys.path 中排除，使用环境里安装的原版
_clip_baseline_dir = os.path.dirname(os.path.abspath(__file__))
_sys_path_orig = [p for p in sys.path if _clip_baseline_dir not in p]
sys.path = _sys_path_orig
import clip as _openai_clip   # openai/clip
sys.path.insert(0, _clip_baseline_dir)  # 恢复，供 _CovCLIPStdNet 用

def load_clip_model():
    model, _ = _openai_clip.load('ViT-B/16', device=DEVICE)
    model = model.float().eval()
    return model, _openai_clip

# ── 图像预处理（CLIP 标准） ───────────────────────────────
preprocess = T.Compose([
    T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711]),
])

# ── 主函数 ───────────────────────────────────────────────
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print('Loading CLIP ViT-B/16 ...')
    clip_model, openai_clip = load_clip_model()

    print('Loading CovCLIP std net ...')
    std_net = load_std_net(STD_NET_PATH)

    # 1. 读取 novel.json，按类别分组
    d = json.load(open(NOVEL_JSON))
    img_paths = d['image_names']
    img_labels = d['image_labels']

    from collections import defaultdict
    class2paths = defaultdict(list)
    for p, l in zip(img_paths, img_labels):
        class2paths[l].append(p)

    n_classes = len(EUROSAT_LABELS)

    # 2. 提取视觉特征 [N_total, 512]
    print(f'\nExtracting visual features ({N_PER_CLASS} images/class × {n_classes} classes) ...')
    all_feats  = []
    all_labels = []

    with torch.no_grad():
        for cls_id, paths in sorted(class2paths.items()):
            sampled = paths[:N_PER_CLASS]
            batch_imgs = []
            for p in sampled:
                try:
                    img = preprocess(Image.open(p).convert('RGB'))
                    batch_imgs.append(img)
                except Exception as e:
                    print(f'  [warn] skip {p}: {e}')
            if not batch_imgs:
                continue
            batch_tensor = torch.stack(batch_imgs).to(DEVICE)  # [N, 3, 224, 224]
            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                feats = clip_model.encode_image(batch_tensor)   # [N, 512]
            feats = feats.float()                                # fp32
            all_feats.append(feats)
            all_labels.extend([cls_id] * len(batch_imgs))
            print(f'  class {cls_id} ({EUROSAT_LABELS[cls_id]}): {len(batch_imgs)} imgs, '
                  f'feat norm avg={feats.norm(dim=-1).mean():.2f}')

    all_feats  = torch.cat(all_feats, dim=0).cpu()   # [N_total, 512]
    all_labels = torch.tensor(all_labels)

    # 3. 计算各维度的视觉方差
    # 3a. 全局方差
    global_var = all_feats.var(dim=0)  # [512]

    # 3b. 类内方差：每类内部 var，再对类平均
    within_class_vars = []
    for cls_id in range(n_classes):
        mask = all_labels == cls_id
        if mask.sum() < 2:
            continue
        cls_feats = all_feats[mask]      # [N_cls, 512]
        within_class_vars.append(cls_feats.var(dim=0))
    within_class_var = torch.stack(within_class_vars).mean(dim=0)  # [512]

    # 4. 获取 std net 的 σ 预测
    print('\nComputing text σ predictions ...')
    texts = [CTX + name for name in EUROSAT_LABELS]
    with torch.no_grad():
        tokens = openai_clip.tokenize(texts).to(DEVICE)
        with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
            text_feats = clip_model.encode_text(tokens)
        text_feats = text_feats.float()
        text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)  # [10, 512]
        sigma = std_net(text_feats)       # [10, 512]
        sigma_mean = sigma.abs().mean(dim=0).cpu()  # [512]

    # 5. minor mask
    k_minor = max(1, int(512 * MINOR_RATIO))
    _, minor_idx = torch.topk(sigma_mean, k_minor, largest=False)
    minor_mask = torch.zeros(512, dtype=torch.bool)
    minor_mask[minor_idx] = True
    major_mask = ~minor_mask

    # 6. 计算相关性
    corr_global, p_global = spearmanr(sigma_mean.numpy(), global_var.numpy())
    corr_within, p_within = spearmanr(sigma_mean.numpy(), within_class_var.numpy())

    # 7. 次方向 vs 主方向的视觉方差对比
    minor_var_mean = within_class_var[minor_mask].mean().item()
    minor_var_std  = within_class_var[minor_mask].std().item()
    major_var_mean = within_class_var[major_mask].mean().item()
    major_var_std  = within_class_var[major_mask].std().item()
    ratio = minor_var_mean / (major_var_mean + 1e-8)

    # 8. 打印结果
    print('\n' + '='*60)
    print('  假设验证：次方��� = 捷径？')
    print('='*60)
    print(f'[σ_text 统计]  min={sigma_mean.min():.4f}  max={sigma_mean.max():.4f}  mean={sigma_mean.mean():.4f}')
    print(f'[视觉方差(全局)] min={global_var.min():.4f}  max={global_var.max():.4f}  mean={global_var.mean():.4f}')
    print(f'[视觉方差(类内)] min={within_class_var.min():.4f}  max={within_class_var.max():.4f}  mean={within_class_var.mean():.4f}')
    print()
    print(f'Spearman(σ_text, global_var)      = {corr_global:+.4f}  p={p_global:.4f}')
    print(f'Spearman(σ_text, within_class_var)= {corr_within:+.4f}  p={p_within:.4f}')
    print()
    print(f'次方向 (最小{MINOR_RATIO*100:.0f}% σ，共{k_minor}维) 的类内视觉方差: {minor_var_mean:.4f} ± {minor_var_std:.4f}')
    print(f'主方向 (最大{(1-MINOR_RATIO)*100:.0f}% σ，共{512-k_minor}维) 的类内视觉方差: {major_var_mean:.4f} ± {major_var_std:.4f}')
    print(f'比值 (次/主) = {ratio:.4f}  → 越>1说明假设越成立')
    print()
    if ratio > 1.2 and p_within < 0.05:
        verdict = '假设成立 ✅  次方向确实是捷径高风险区域，suppress 方向正确'
    elif ratio < 0.8:
        verdict = '假设相反 ❌  次方向视觉方差更小，suppress 方向选反了！'
    else:
        verdict = '假设不明显 ⚠️  次方向与主方向差异不显著，std net 迁移性有限'
    print(f'结论: {verdict}')
    print('='*60)

    # 9. 可视化
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 散点图：σ_text vs within_class_var
    ax = axes[0]
    colors = ['red' if m else 'steelblue' for m in minor_mask.numpy()]
    ax.scatter(sigma_mean.numpy(), within_class_var.numpy(), c=colors, alpha=0.4, s=10)
    ax.set_xlabel('σ_text (std net prediction)')
    ax.set_ylabel('Within-class visual variance (EuroSAT)')
    ax.set_title(f'Spearman r={corr_within:+.3f}, p={p_within:.3f}\n红色=次方向(minor), 蓝色=主方向(major)')

    # 直方图：次方向 vs 主方向的类内方差分布
    ax = axes[1]
    ax.hist(within_class_var[minor_mask].numpy(), bins=30, alpha=0.6,
            color='red', label=f'Minor ({k_minor} dims): mean={minor_var_mean:.4f}')
    ax.hist(within_class_var[major_mask].numpy(), bins=30, alpha=0.6,
            color='steelblue', label=f'Major ({512-k_minor} dims): mean={major_var_mean:.4f}')
    ax.set_xlabel('Within-class visual variance')
    ax.set_ylabel('Count')
    ax.set_title(f'Minor vs Major 类内视觉方差分布\n比值(次/主)={ratio:.3f}')
    ax.legend()

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, 'verify_hypothesis.png')
    plt.savefig(out_path, dpi=150)
    print(f'\n图像已保存至: {out_path}')

if __name__ == '__main__':
    main()
