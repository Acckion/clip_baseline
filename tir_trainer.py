"""
TIR (Token Importance Recalibration) Training Script
Based on paper: Addressing Exacerbated Attention Sink for Source-Free Cross-Domain Few-Shot Learning
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import torch.optim
import random
import os

from data.datamgr import SetDataManager
from utils import one_hot
import torch.nn.functional as F

from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

from options.options_coop import parse_args
from optimizer import build_optimizer

_tokenizer = _Tokenizer()


def load_clip_to_cpu(args):
    backbone_name = args.model_name
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    model = clip.build_model(state_dict or model.state_dict())
    return model


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x).type(self.dtype)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        return x


class PromptLearner(nn.Module):
    def __init__(self, args, classnames, clip_model):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = args.n_ctx
        ctx_init = args.ctx_init
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = args.img_size

        if ctx_init:
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = len(ctx_init.split(" "))
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1: 1 + n_ctx, :]
            prompt_prefix = ctx_init
        else:
            if args.csc:
                ctx_vectors = torch.empty(n_cls, n_ctx, ctx_dim, dtype=dtype)
            else:
                ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        self.ctx = nn.Parameter(ctx_vectors)

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]

        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])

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

        if self.class_token_position == "end":
            prompts = torch.cat([prefix, ctx, suffix], dim=1)
        elif self.class_token_position == "middle":
            half_n_ctx = self.n_ctx // 2
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i: i + 1, :, :]
                class_i = suffix[i: i + 1, :name_len, :]
                suffix_i = suffix[i: i + 1, name_len:, :]
                ctx_i_half1 = ctx[i: i + 1, :half_n_ctx, :]
                ctx_i_half2 = ctx[i: i + 1, half_n_ctx:, :]
                prompt = torch.cat([prefix_i, ctx_i_half1, class_i, ctx_i_half2, suffix_i], dim=1)
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)
        elif self.class_token_position == "front":
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i: i + 1, :, :]
                class_i = suffix[i: i + 1, :name_len, :]
                suffix_i = suffix[i: i + 1, name_len:, :]
                ctx_i = ctx[i: i + 1, :, :]
                prompt = torch.cat([prefix_i, class_i, ctx_i, suffix_i], dim=1)
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)
        else:
            raise ValueError

        return prompts


class TIRModule(nn.Module):
    """
    Token Importance Recalibration Module
    Dynamically re-weights visual tokens based on their relevance to target classes
    """
    def __init__(self, visual_dim, text_dim, alpha=3.0, beta=0.5, k=5):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.k = k

        self.proj = nn.Linear(visual_dim, text_dim)
        self.ln = nn.LayerNorm(visual_dim)

    def forward(self, visual_tokens, text_embeddings):
        """
        Args:
            visual_tokens: [B, M, D_v] - B batch, M tokens, D_v visual dim
            text_embeddings: [B, K, D_t] - B batch, K classes, D_t text dim
        Returns:
            recalibrated_features: [B, M, D_v]
        """
        B, M, D_v = visual_tokens.shape
        K = text_embeddings.shape[1]

        projected = self.ln(visual_tokens)
        projected = self.proj(projected)

        projected_norm = F.normalize(projected, dim=-1)
        text_norm = F.normalize(text_embeddings, dim=-1)

        similarity = torch.matmul(projected_norm, text_norm.transpose(-2, -1))

        topk_values, topk_indices = torch.topk(similarity, self.k, dim=-1)

        binary_matrix = torch.zeros_like(similarity)
        for b in range(B):
            for k_idx in range(K):
                binary_matrix[b, topk_indices[b, k_idx], k_idx] = 1.0

        sum_scores = binary_matrix.sum(dim=-1)

        weights = torch.ones_like(sum_scores)
        mask = sum_scores > 0
        weights[mask] = 1 - self.beta * (sum_scores[mask] - self.alpha)
        weights = torch.clamp(weights, min=0.0, max=2.0)

        recalibrated_features = weights.unsqueeze(-1) * visual_tokens

        return recalibrated_features


class TIRVisualEncoder(nn.Module):
    """
    Vision Transformer with TIR modules inserted at specific layers.
    According to paper: TIR is inserted between blocks 8-9 and 10-11.
    """
    def __init__(self, base_visual, tir_layer_indices=[8, 10], alpha=3.0, beta=0.5, k=5):
        super().__init__()
        self.base_visual = base_visual
        self.tir_layers = tir_layer_indices
        self.tir_modules = nn.ModuleDict()

        visual_dim = base_visual.width

        for layer_idx in tir_layers:
            self.tir_modules[str(layer_idx)] = TIRModule(
                visual_dim, visual_dim, alpha, beta, k
            )

    def forward(self, x, text_embeddings=None, params=None):
        if params is None:
            class _P:
                aux_container = {}
                aux_param = 9999
                text_attn_drop_rate = 0.0
                visual_attn_drop_rate = 0.0
            params = _P()

        if 'v_proj' not in params.aux_container.keys():
            params.aux_container['v_proj'] = self.base_visual.proj
            params.aux_container['ln_post_w'] = self.base_visual.ln_post.weight
            params.aux_container['ln_post_b'] = self.base_visual.ln_post.bias

        x = self.base_visual.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1)
        x = x.permute(0, 2, 1)
        x = torch.cat([
            self.base_visual.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device),
            x
        ], dim=1)
        params.aux_container['img_pos'] = self.base_visual.positional_embedding.to(x.dtype).unsqueeze(0).permute(1, 0, 2)
        x = x + self.base_visual.positional_embedding.to(x.dtype)

        x = self.base_visual.ln_pre(x)
        x = x.permute(1, 0, 2)

        for i, block in enumerate(self.base_visual.transformer.resblocks):
            params.aux_container['visual_block_id'] = i
            x = block(x, is_visual=True, params=params)

            if i in self.tir_layers and text_embeddings is not None:
                cls_token = x[:, 0:1, :]
                visual_tokens = x[:, 1:, :]
                recalibrated = self.tir_modules[str(i)](visual_tokens, text_embeddings)
                x = torch.cat([cls_token, recalibrated], dim=1)

        x = x.permute(1, 0, 2)
        x = self.base_visual.ln_post(x[:, 0, :])

        if self.base_visual.proj is not None:
            x = x @ self.base_visual.proj

        return x


class TIRCLIP(nn.Module):
    """
    CLIP model with TIR-enhanced visual encoder
    """
    def __init__(self, args, classnames, clip_model, tir_layers=[8, 10], alpha=3.0, beta=0.5, k=5):
        super().__init__()
        self.prompt_learner = PromptLearner(args, classnames, clip_model)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.image_encoder = TIRVisualEncoder(clip_model.visual, tir_layers, alpha, beta, k)
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype

    def forward(self, image):
        prompts = self.prompt_learner()
        tokenized_prompts = self.tokenized_prompts
        text_features = self.text_encoder(prompts, tokenized_prompts)

        image_features = self.image_encoder(image.type(self.dtype), text_features)

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        logit_scale = self.logit_scale.exp()
        logits = logit_scale * image_features @ text_features.t()

        return logits


def finetune(args, dataset):
    n_way = args.test_n_way
    n_support = args.n_shot
    n_query = 15

    iter_num = 100 if args.n_shot == 1 else 400
    total_num = 0
    acc_all = []

    image_size = 224
    split = args.split
    loadfile = os.path.join(args.data_path, dataset, split + '.json')
    datamgr = SetDataManager(image_size, n_way, n_support, n_query, n_eposide=iter_num)
    data_loader = datamgr.get_data_loader(loadfile, aug=args.aug)

    if dataset == "CropDiseases":
        label_names = ["Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust",
                       "Apple___healthy", "Blueberry___healthy", "Cherry_(including_sour)___Powdery_mildew",
                       "Cherry_(including_sour)___healthy", "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
                       "Corn_(maize)___Common_rust_", "Corn_(maize)___Northern_Leaf_Blight", "Corn_(maize)___healthy",
                       "Grape___Black_rot", "Grape___Esca_(Black_Measles)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
                       "Grape___healthy", "Orange___Haunglongbing_(Citrus_greening)", "Peach___Bacterial_spot",
                       "Peach___healthy", "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy",
                       "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
                       "Raspberry___healthy", "Soybean___healthy", "Squash___Powdery_mildew",
                       "Strawberry___Leaf_scorch", "Strawberry___healthy", "Tomato___Bacterial_spot",
                       "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___Leaf_Mold",
                       "Tomato___Septoria_leaf_spot", "Tomato___Spider_mites Two-spotted_spider_mite",
                       "Tomato___Target_Spot", "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
                       "Tomato___Tomato_mosaic_virus", "Tomato___healthy"]
    elif dataset == "EuroSAT":
        label_names = ["Annual Crop Land", "Forest", "Herbaceous Vegetation Land",
                       "Highway or Road", "Industrial Buildings", "Pasture Land",
                       "Permanent Crop Land", "Residential Buildings", "River", "Sea or Lake"]
    elif dataset == "ISIC":
        label_names = ["Melanoma", "Melanocytic Nevus", "Basal Cell Carcinoma",
                       "Actinic Keratosis", "Benign Keratosis", "Dermatofibroma", "Vascular Lesion"]
    else:
        label_names = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
                       "Mass", "Nodule", "Pneumothorax"]

    for _, (x, y) in enumerate(data_loader):
        idxs = [row[0].item() for row in y]
        curr_classnames = [label_names[idx] for idx in idxs]

        clip_model = load_clip_to_cpu(args)

        tir_alpha = 3.0
        tir_beta = 0.5
        tir_k = 5
        tir_layers = [8, 10]

        tir_model = TIRCLIP(args, curr_classnames, clip_model, tir_layers, tir_alpha, tir_beta, tir_k)

        for name, param in tir_model.named_parameters():
            if "prompt_learner" not in name and "tir_modules" not in name:
                param.requires_grad_(False)
        tir_model.cuda()

        n_query = x.size(1) - n_support
        x = x.cuda()
        x_var = Variable(x)

        batch_size = 9999
        support_size = n_way * n_support

        y_a_i = Variable(torch.from_numpy(np.repeat(range(n_way), n_support))).cuda()
        x_b_i = x_var[:, n_support:, :, :, :].contiguous().view(n_way * n_query, *x.size()[2:])
        x_a_i = x_var[:, :n_support, :, :, :].contiguous().view(n_way * n_support, *x.size()[2:])

        trainable_params = list(tir_model.prompt_learner.parameters()) + list(tir_model.image_encoder.tir_modules.parameters())
        tir_optim = torch.optim.Adam(trainable_params, lr=args.lr)

        total_epoch = 100
        tir_model.train()
        for epoch in range(total_epoch):
            rand_id = np.random.permutation(support_size)

            for j in range(0, support_size, batch_size):
                tir_optim.zero_grad()

                selected_id = torch.from_numpy(rand_id[j: min(j + batch_size, support_size)]).cuda()

                z_batch = x_a_i[selected_id]
                y_batch = y_a_i[selected_id]
                output = tir_model(z_batch)
                loss = F.cross_entropy(output, y_batch)
                loss.backward()
                tir_optim.step()

        tir_model.eval()

        output = tir_model(x_b_i.cuda())
        y_query = np.repeat(range(n_way), n_query)
        topk_scores, topk_labels = output.data.topk(1, 1, True, True)
        topk_ind = topk_labels.cpu().numpy()

        top1_correct = np.sum(topk_ind[:, 0] == y_query)
        correct_this, count_this = float(top1_correct), len(y_query)
        acc_all.append((correct_this / count_this * 100))

        if total_num % 100 == 0:
            acc_all_np = np.asarray(acc_all)
            acc_mean = np.mean(acc_all_np)
            acc_std = np.std(acc_all_np)
            print(dataset, '|', total_num, '/', iter_num, ' TIR Acc = %4.2f%% +- %4.2f%%' % (acc_mean, 1.96 * acc_std / np.sqrt(total_num + 1)))

        total_num = total_num + 1

    acc_all = np.asarray(acc_all)
    acc_mean = np.mean(acc_all)
    acc_std = np.std(acc_all)
    print(dataset, '%d TIR Test Acc = %4.2f%% +- %4.2f%%' % (iter_num, acc_mean, 1.96 * acc_std / np.sqrt(iter_num)))


if __name__ == '__main__':
    seed = 1
    print("set seed = %d" % seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    params = parse_args('test')
    print('TIR FineTune! {} shots on {} dataset'.format(params.n_shot, params.dataset))

    if params.dataset == 'multi':
        all_dataset = ['CropDiseases', 'EuroSAT', 'ISIC2018', 'ChestX']
        for test_dataset in all_dataset:
            acc = finetune(params, test_dataset)
    else:
        acc = finetune(params, params.dataset)