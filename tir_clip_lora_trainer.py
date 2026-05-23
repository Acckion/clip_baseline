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


_tokenizer = _Tokenizer()


class TIRModule(nn.Module):
    """
    Token Importance Recalibration Module
    Paper: Dynamically re-weights tokens based on their relevance with target-domain classes
    score_mode:
        - 'sum': original paper method (count how many classes attend to each token)
        - 'margin': margin score = pos_sim - max_neg_sim (discriminativeness measure)
        - 'margin_rank': relative ranking + negative margin suppression
    """
    def __init__(self, visual_dim=768, text_dim=512, alpha=3.0, beta=0.5, topk_ratio=0.3,
                 inhibit=True, enhance=True, score_mode='sum', temperature=1.0, topk_neg_k=1):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.topk_ratio = topk_ratio
        self.inhibit = inhibit
        self.enhance = enhance
        self.score_mode = score_mode
        self.temperature = temperature
        self.topk_neg_k = topk_neg_k
        self.proj = nn.Linear(visual_dim, text_dim)
        self.ln = nn.LayerNorm(visual_dim)

    def forward(self, visual_tokens, text_embeddings):
        """
        visual_tokens: [B, M, D_v] - B=batch, M=token数, D_v=视觉维度
        text_embeddings: [K, D_t] - K=类数, D_t=文本维度
        """
        B, M, D_v = visual_tokens.shape
        K = text_embeddings.shape[0]

        projected = self.ln(visual_tokens)
        projected = self.proj(projected)
        projected_norm = F.normalize(projected, dim=-1)
        text_norm = F.normalize(text_embeddings, dim=-1)
        similarity = torch.matmul(projected_norm, text_norm.transpose(-2, -1))

        if self.score_mode == 'sum':
            k = max(1, int(M * self.topk_ratio))
            _, topk_indices = torch.topk(similarity, k, dim=1)

            binary_matrix = torch.zeros_like(similarity)
            batch_indices = torch.arange(B, device=similarity.device).unsqueeze(1).unsqueeze(2).expand(B, k, K)
            class_indices = torch.arange(K, device=similarity.device).unsqueeze(0).unsqueeze(0).expand(B, k, K)
            binary_matrix[batch_indices.reshape(B * k * K), topk_indices.reshape(B * k * K), class_indices.reshape(B * k * K)] = 1.0

            sum_scores = binary_matrix.sum(dim=-1)

            weights = torch.ones_like(sum_scores, dtype=torch.float32)
            mask = sum_scores > 0

            if self.inhibit and self.enhance:
                weights[mask] = 1 - self.beta * (sum_scores[mask] - self.alpha)
            elif self.inhibit and not self.enhance:
                weights[mask] = 1 - self.beta * sum_scores[mask]
            elif not self.inhibit and self.enhance:
                weights = torch.where(sum_scores > 0,
                                      1 + self.beta * (self.alpha - sum_scores),
                                      torch.ones_like(sum_scores))
            else:
                weights = torch.ones_like(sum_scores)

        elif self.score_mode == 'margin':
            all_sim_sorted, _ = similarity.sort(dim=2, descending=True)
            max_sim = all_sim_sorted[:, :, 0]

            if self.topk_neg_k > 1:
                topk_neg_sim = all_sim_sorted[:, :, 1:self.topk_neg_k+1]
                neg_sim = topk_neg_sim.mean(dim=2)
            else:
                neg_sim = all_sim_sorted[:, :, 1]

            raw_margin = max_sim - neg_sim
            margin_scores = raw_margin / self.temperature

            weights = torch.ones(B, M, dtype=margin_scores.dtype, device=visual_tokens.device)
            mask = margin_scores > 0

            if self.inhibit and self.enhance:
                weights[mask] = 1 - self.beta * (margin_scores[mask] - self.alpha)
            elif self.inhibit and not self.enhance:
                weights[mask] = 1 - self.beta * margin_scores[mask]
            elif not self.inhibit and self.enhance:
                weights = torch.where(mask,
                                      1 + self.beta * (self.alpha - margin_scores),
                                      torch.ones_like(margin_scores))
            else:
                weights = torch.ones_like(margin_scores)

        elif self.score_mode == 'margin_rank':
            all_sim_sorted, _ = similarity.sort(dim=2, descending=True)
            max_sim = all_sim_sorted[:, :, 0]
            second_max_sim = all_sim_sorted[:, :, 1]
            margin_scores = max_sim - second_max_sim

            weights = torch.ones(B, M, dtype=torch.float32, device=visual_tokens.device)
            mask_positive = margin_scores > 0
            mask_negative = margin_scores <= 0

            if self.inhibit and self.enhance:
                rank_scores = torch.argsort(torch.argsort(margin_scores, dim=1), dim=1).float()
                rank_scores = rank_scores / M
                weights[mask_negative] = 1 - self.beta * 0.5
                weights[mask_positive] = 1 + self.beta * rank_scores[mask_positive]
            elif self.inhibit and not self.enhance:
                rank_scores = torch.argsort(torch.argsort(margin_scores, dim=1), dim=1).float()
                rank_scores = rank_scores / M
                weights[mask_negative] = 1 - self.beta * 0.5
                weights[mask_positive] = 1 - self.beta * (1 - rank_scores[mask_positive])
            elif not self.inhibit and self.enhance:
                rank_scores = torch.argsort(torch.argsort(margin_scores, dim=1), dim=1).float()
                rank_scores = rank_scores / M
                weights = 1 + self.beta * rank_scores
            else:
                weights = torch.ones_like(margin_scores)

        elif self.score_mode == 'margin_rank_v2':
            sorted_indices = similarity.argsort(dim=2, descending=True)
            pos_class = torch.zeros(B, M, dtype=torch.long, device=visual_tokens.device)
            pos_ranks = (sorted_indices == pos_class.unsqueeze(2)).cumsum(dim=2).sum(dim=2) - 1
            rank_margin = pos_ranks.float() / (K - 1)
            margin_scores = rank_margin

            weights = torch.ones(B, M, dtype=torch.float32, device=visual_tokens.device)
            mask = margin_scores > 0

            if self.inhibit and self.enhance:
                weights[mask] = 1 - self.beta * (margin_scores[mask] - self.alpha)
            elif self.inhibit and not self.enhance:
                weights[mask] = 1 - self.beta * margin_scores[mask]
            elif not self.inhibit and self.enhance:
                weights = torch.where(mask,
                                      1 + self.beta * (self.alpha - margin_scores),
                                      torch.ones_like(margin_scores))
            else:
                weights = torch.ones_like(margin_scores)
        else:
            weights = torch.ones(B, M, dtype=torch.float32, device=visual_tokens.device)

        weights = torch.clamp(weights, min=0.0, max=2.0)

        recalibrated_features = weights.unsqueeze(-1) * visual_tokens
        return recalibrated_features


class TIRVisionTransformer(nn.Module):
    """
    Vision Transformer with TIR inserted at specified layers
    """
    def __init__(self, base_visual, tir_layers=[8, 10], visual_dim=768, text_dim=512, alpha=3.0, beta=0.5, topk_ratio=0.3,
                 inhibit=True, enhance=True, score_mode='sum', temperature=1.0, topk_neg_k=1):
        super().__init__()
        self.base_visual = base_visual
        self.tir_layers = tir_layers
        self.tir_modules = nn.ModuleDict()
        for layer_idx in tir_layers:
            self.tir_modules[str(layer_idx)] = TIRModule(
                visual_dim=visual_dim,
                text_dim=text_dim,
                alpha=alpha,
                beta=beta,
                topk_ratio=topk_ratio,
                inhibit=inhibit,
                enhance=enhance,
                score_mode=score_mode,
                temperature=temperature,
                topk_neg_k=topk_neg_k
            )
        self.visual_dim = visual_dim
        self.text_dim = text_dim

    def forward(self, x, text_embeddings=None, params=None):
        if params is None:
            class _P:
                aux_container = {}
                aux_param = 9999
                aux_param2 = 9999
                text_attn_drop_rate = 0.0
                visual_attn_drop_rate = 0.0
            params = _P()

        if 'v_proj' not in params.aux_container.keys():
            params.aux_container['v_proj'] = self.base_visual.proj
            params.aux_container['ln_post_w'] = self.base_visual.ln_post.weight
            params.aux_container['ln_post_b'] = self.base_visual.ln_post.bias
            params.aux_container['ln_post'] = self.base_visual.ln_post

        x = self.base_visual.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        x = torch.cat([self.base_visual.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], dim=1)
        x = x + self.base_visual.positional_embedding.to(x.dtype)
        params.aux_container['img_pos'] = self.base_visual.positional_embedding.to(x.dtype).unsqueeze(0).permute(1, 0, 2)
        x = self.base_visual.ln_pre(x)
        x = x.permute(1, 0, 2)

        for i, block in enumerate(self.base_visual.transformer.resblocks):
            params.aux_container['visual_block_id'] = i
            x = block(x, is_visual=True, params=params)

            if i in self.tir_layers and text_embeddings is not None:
                cls_token = x[0:1, :, :]
                visual_tokens = x[1:, :, :]
                recalibrated = self.tir_modules[str(i)](visual_tokens, text_embeddings)
                x = torch.cat([cls_token, recalibrated], dim=0)

        x = x.permute(1, 0, 2)
        x = self.base_visual.ln_post(x[:, 0, :])
        if self.base_visual.proj is not None:
            x = x @ self.base_visual.proj

        return x


class TIRCLIP(nn.Module):
    """
    CLIP with TIR integrated into visual encoder
    """
    def __init__(self, base_clip, tir_layers=[8, 10], visual_dim=768, text_dim=512, alpha=3.0, beta=0.5, topk_ratio=0.3,
                 inhibit=True, enhance=True, score_mode='sum', temperature=1.0, topk_neg_k=1):
        super().__init__()
        self.visual = TIRVisionTransformer(
            base_clip.visual,
            tir_layers=tir_layers,
            visual_dim=visual_dim,
            text_dim=text_dim,
            alpha=alpha,
            beta=beta,
            topk_ratio=topk_ratio,
            inhibit=inhibit,
            enhance=enhance,
            score_mode=score_mode,
            temperature=temperature,
            topk_neg_k=topk_neg_k
        )
        self.transformer = base_clip.transformer
        self.positional_embedding = base_clip.positional_embedding
        self.ln_final = base_clip.ln_final
        self.text_projection = base_clip.text_projection
        self.logit_scale = base_clip.logit_scale
        self.token_embedding = base_clip.token_embedding
        self.dtype = base_clip.dtype

    def encode_image(self, image, text_embeddings=None, params=None):
        if text_embeddings is not None:
            return self.visual(image, text_embeddings=text_embeddings, params=params)
        return self.visual(image, params=params)

    def encode_text(self, text, params=None):
        x = self.token_embedding(text).type(self.dtype)
        x = x + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)
        x = self.transformer(x, params)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x).type(self.dtype)
        x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ self.text_projection
        return x


def load_clip_to_cpu(args):
    backbone_name = args.backbone
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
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

def evaluate(args, clip_model, classnames, images, text_embeddings=None, use_tir=True):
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
            image_features = clip_model.encode_image(images, text_features if use_tir else None)
        image_features = image_features/image_features.norm(dim=-1, keepdim=True)

    logit_scale = clip_model.logit_scale.exp()
    logits = logit_scale * image_features @ text_features.t()
    return logits

def forward(args, clip_model, classnames, images, text_embeddings=None, use_tir=True):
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
            image_features = clip_model.encode_image(images, text_features if use_tir else None)
    else:
        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                image_features = clip_model.encode_image(images, text_features if use_tir else None)
    image_features = image_features/image_features.norm(dim=-1, keepdim=True)

    logit_scale = clip_model.logit_scale.exp()
    cosine_similarity = logit_scale * image_features @ text_features.t()

    return cosine_similarity

def finetune(args, dataset):

    current_time = datetime.now()
    time_str = current_time.strftime("%Y-%m-%d %H:%M:%S")
    out_file = 'output/log/'+dataset + '/tir_lora/'
    if os.path.exists(out_file):
        out_file = out_file + time_str+'.txt'
        out = open(out_file, 'a')
    else:
        os.makedirs('output/log/'+dataset + '/tir_lora')
        out_file = out_file + time_str+'.txt'
        out = open(out_file, 'a')

    n_way = args.test_n_way
    n_support = args.n_shot
    n_query = 15

    total_num = 0
    iter_num = 100 if args.n_shot == 1 else 400
    if args.test_iter_num is not None:
        iter_num = args.test_iter_num
    acc_all = []

    image_size = 224
    split = args.split
    loadfile = os.path.join(args.data_path, dataset, split + '.json')
    datamgr = SetDataManager(image_size, n_way, n_support, n_query, n_eposide = iter_num)
    data_loader = datamgr.get_data_loader(loadfile, aug = args.aug)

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
    elif dataset == "ISIC" or dataset == "ISIC2018":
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

    for i, (x, y) in enumerate(data_loader):

        idxs = [row[0].item() for row in y]
        batch_classnames = [label_names[idx] for idx in idxs]

        model = load_clip_to_cpu(args)
        list_lora_layers = apply_lora(args, model)
        mark_only_lora_as_trainable(model)

        tir_clip = TIRCLIP(
            model,
            tir_layers=args.tir_layers if hasattr(args, 'tir_layers') else [8, 10],
            visual_dim=768,
            text_dim=512,
            alpha=args.tir_alpha if hasattr(args, 'tir_alpha') else 3.0,
            beta=args.tir_beta if hasattr(args, 'tir_beta') else 0.5,
            topk_ratio=args.tir_topk_ratio if hasattr(args, 'tir_topk_ratio') else 0.3,
            inhibit=True,
            enhance=True,
            score_mode=args.score_mode,
            temperature=args.tir_temperature if hasattr(args, 'tir_temperature') else 1.0,
            topk_neg_k=args.tir_topk_neg_k if hasattr(args, 'tir_topk_neg_k') else 1
        )

        total_epoch = args.total_epoch
        batch_size = 9999

        params = get_lora_parameters(tir_clip)
        tir_params = []
        for name, param in tir_clip.named_parameters():
            if 'tir' in name:
                tir_params.append(param)

        optimizer = torch.optim.AdamW(params + tir_params, lr=args.lr)
        tir_clip = tir_clip.cuda()

        n_query = x.size(1) - n_support
        x = x.cuda()
        x_var = Variable(x)

        support_size = n_way * n_support

        y_a_i = Variable(torch.from_numpy(np.repeat(range(n_way), n_support))).cuda()
        x_b_i = x_var[:, n_support:,:,:,:].contiguous().view(n_way* n_query, *x.size()[2:])
        x_a_i = x_var[:,:n_support,:,:,:].contiguous().view(n_way* n_support, *x.size()[2:])

        epoch_loss = []
        tir_clip.train()
        for epoch in range(total_epoch):
            rand_id = np.random.permutation(support_size)

            for j in range(0, support_size, batch_size):
                optimizer.zero_grad()
                selected_id = torch.from_numpy(rand_id[j: min(j+batch_size, support_size)]).cuda()

                z_batch = x_a_i[selected_id]
                y_batch = y_a_i[selected_id]

                logits = forward(args, tir_clip, batch_classnames, z_batch, use_tir=True)
                loss = F.cross_entropy(logits, y_batch)

                epoch_loss.append(loss.cpu().detach().numpy())
                loss.backward()
                optimizer.step()

        if args.save_lora:
            save_lora(args, list_lora_layers)

        tir_clip.eval()
        output = evaluate(args, tir_clip, batch_classnames, x_b_i.cuda(), use_tir=getattr(args, 'test_use_tir', False))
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

        if total_num % 100 == 0:
            acc_all_np = np.asarray(acc_all)
            acc_mean = np.mean(acc_all_np)
            acc_std = np.std(acc_all_np)
            print(dataset, '|', total_num, '/', iter_num, ' Acc = %4.2f%% +- %4.2f%%' %(acc_mean, 1.96 * acc_std/np.sqrt(total_num+1)))

        total_num = total_num + 1

    acc_all = np.asarray(acc_all)
    acc_mean = np.mean(acc_all)
    acc_std = np.std(acc_all)
    log_str = dataset + ' %d Test Acc = %4.2f%% +- %4.2f%%' %(iter_num,  acc_mean, 1.96* acc_std/np.sqrt(iter_num))
    log(out, log_str)

# --- main ---
if __name__ == '__main__':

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
        all_dataset = ['CropDiseases', 'EuroSAT', 'ISIC2018', 'ChestX']
        for test_dataset in all_dataset:
            params.dataset = test_dataset
            acc = finetune(params, test_dataset)

    else:
        acc = finetune(params, params.dataset)