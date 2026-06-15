import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable
import torch.optim
import random
import os

import torch.optim

from data.datamgr import SetDataManager # use this line if aug is not used
#from data.datamgr_aug import SetDataManager # use this line if aug
from options.options_coop_lora import parse_args

from utils import *
from lora_utils import *
import torch.nn.functional as F

from datetime import datetime

from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

from loralib.utils import apply_lora, get_lora_parameters
from rw_cpac import (compute_rw_cpac_losses, compute_support_prototypes,
                     compute_alignment_loss, compute_dc_directions,
                     apply_dc_anchor, compute_gate_loss)
from margin_sharpen import apply_maps, apply_mfss

import os

#import time
#time.sleep(5400)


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

class TextEncoder(nn.Module):  # 文本分支
    def __init__(self, clip_model, params):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype
        #self.pos_randnlea = torch.nn.Parameter(torch.randn(self.positional_embedding.shape).cuda())
        #self.pos_rate = torch.nn.Parameter(torch.ones(1).cuda()*params.pos_rate)

        #self.alphas = torch.nn.Parameter(torch.zeros(12 - int(params.aux_param)) - 4.6) # 0.01 after softplus
        #self.alphas = torch.zeros(12 - int(params.aux_param)) + params.aux_param2


    def forward(self, prompts, tokenized_prompts, params=None):
        # print(prompts[0][0][0])
        #pos = self.pos_randnlea
        params.aux_container['txt_pos'] = self.positional_embedding.type(self.dtype).unsqueeze(0).permute(1, 0, 2)
        params.aux_container['tokenized_prompts_argmax'] = tokenized_prompts.argmax(dim=-1)
        #zero_x = torch.zeros(self.positional_embedding.type(self.dtype).shape).cuda()[5:,:]

        '''
        ratio_a = params.beta_a
        ratio_b = params.beta_b

        if self.training:
            import numpy as np
            w = np.random.beta(ratio_a, ratio_b,size=1)
            w = torch.tensor(w).cuda().float()
        else:
            w = ratio_a / (ratio_a + ratio_b)
        
        positional_embedding = w * 0.5 * (- self.positional_embedding.type(self.dtype))  + (1 - w) * 0.5 * self.positional_embedding.type(self.dtype)  
        '''
        #x = prompts + self.positional_embedding.type(self.dtype) 
    
        x = prompts +  self.positional_embedding.type(self.dtype)
        #x = prompts + torch.sigmoid(self.pos_rate) * self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        #zero_x = torch.zeros(x.shape).cuda()
        #print(zero_x.shape)
        #x = torch.cat((x[:20,:,:],zero_x[20:,:,:]),dim=0)
        #print(x.shape)
        #exit()
        x = self.transformer(x, params=params)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        #print(torch.arange(x.shape[0]),tokenized_prompts.argmax(dim=-1))#tensor([0, 1, 2, 3, 4]) tensor([11, 12, 11,  7,  9])
        xs = []
        #x_77all = []
        
        
        
        for i in range(12):
            xs.append(self.ln_final(params.aux_container['text_block_output_%d'%i].permute(1, 0, 2)).type(self.dtype)[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection)
            #print((self.ln_final(params.aux_container['text_block_output_%d'%i].permute(1, 0, 2)).type(self.dtype) @ self.text_projection).shape)
            #x_77all.append(self.ln_final(params.aux_container['text_block_output_%d'%i].permute(1, 0, 2)).type(self.dtype) @ self.text_projection)
            
            
        params.aux_container['txt_block_feats'] = xs
        #params.aux_container['txt_block_feats'] = x_77all
        
        return x
        '''
        xs = []
        for i in range(int(params.aux_param), 12):
            xs.append(self.ln_final(params.aux_container['text_block_output_%d'%i].permute(1, 0, 2)).type(self.dtype)[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection)
        xs = torch.stack(xs) # [num_block, num_class, c]
        xs = xs.permute(1, 0, 2) # [num_class, num_block, c]
        #return xs
        xs = F.normalize(xs, dim=-1).half()
        x = xs.mean(dim=1)
        #alphas = F.softplus(self.alphas).half().cuda()
        #ws = alphas / alphas.sum()
        #x = (ws.unsqueeze(0).unsqueeze(-1).cuda() * xs).sum(0).half() # [num_class, c]
        return x
        '''
        '''
        xs = []
        for i in range(int(params.aux_param), 12):
            xs.append(self.ln_final(params.aux_container['text_block_output_%d'%i].permute(1, 0, 2)).type(self.dtype)[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection)
        xs = torch.stack(xs) # [num_block, num_class, c]
        xs = F.normalize(xs, dim=-1).half()
        if self.training:
            epsilon = 0.000001
            #self.distr = torch.distributions.dirichlet.Dirichlet(F.softplus(self.alphas.cuda()) + epsilon)
            self.distr = torch.distributions.dirichlet.Dirichlet(self.alphas.cuda())
            ws = self.distr.rsample().half().cuda()
            xs = xs + torch.randn_like(xs).cuda() * F.softplus(self.alphas.cuda()).unsqueeze(-1).unsqueeze(-1) * params.aux_param
            xs = F.normalize(xs, dim=-1).half()           
        else:
            #alphas = F.softplus(self.alphas).half().cuda()
            alphas = self.alphas
            ws = alphas / alphas.sum()
        x = (ws.unsqueeze(-1).unsqueeze(-1).cuda() * xs).sum(0).half() # [num_class, c]
        return x
        '''




class PromptLearner(nn.Module):  # prompt learner
    def __init__(self, args, classnames, clip_model):
        super().__init__()
        n_cls = len(classnames) 
        n_ctx = args.n_ctx  # context 
        ctx_init = args.ctx_init # context initialization
        # dtype = clip_model.dtype
        dtype = torch.float16
        ctx_dim = clip_model.ln_final.weight.shape[0]
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = args.img_size
        assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

        if ctx_init: # 用给定的words初始化
            # use given words to initialize context vectors
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = len(ctx_init.split(" "))
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1 : 1 + n_ctx, :]
            prompt_prefix = ctx_init

        else:  # 随机初始化
            # random initialization
            if args.csc:
                print("Initializing class-specific contexts")
                ctx_vectors = torch.empty(n_cls, n_ctx, ctx_dim, dtype=dtype)
            else:
                print("Initializing a generic context")
                ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        # print(f'Initial context: "{prompt_prefix}"')
        # print(f"Number of context words (tokens): {n_ctx}")

        self.ctx = nn.Parameter(ctx_vectors)  # to be optimized

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]

        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)
        
        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx :, :])  # CLS, EOS

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor
        self.name_lens = name_lens
        self.class_token_position = args.ctp
        
    def forward(self):
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        prefix = self.token_prefix
        suffix = self.token_suffix

        if self.class_token_position == "end":
            prompts = torch.cat(
                [
                    prefix,  # (n_cls, 1, dim)
                    ctx,     # (n_cls, n_ctx, dim)
                    suffix,  # (n_cls, *, dim)
                ],
                dim=1,
            )

        elif self.class_token_position == "middle":
            half_n_ctx = self.n_ctx // 2
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i : i + 1, :, :]
                class_i = suffix[i : i + 1, :name_len, :]
                suffix_i = suffix[i : i + 1, name_len:, :]
                ctx_i_half1 = ctx[i : i + 1, :half_n_ctx, :]
                ctx_i_half2 = ctx[i : i + 1, half_n_ctx:, :]
                prompt = torch.cat(
                    [
                        prefix_i,     # (1, 1, dim)
                        ctx_i_half1,  # (1, n_ctx//2, dim)
                        class_i,      # (1, name_len, dim)
                        ctx_i_half2,  # (1, n_ctx//2, dim)
                        suffix_i,     # (1, *, dim)
                    ],
                    dim=1,
                )
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        elif self.class_token_position == "front":
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i : i + 1, :, :]
                class_i = suffix[i : i + 1, :name_len, :]
                suffix_i = suffix[i : i + 1, name_len:, :]
                ctx_i = ctx[i : i + 1, :, :]
                prompt = torch.cat(
                    [
                        prefix_i,  # (1, 1, dim)
                        class_i,   # (1, name_len, dim)
                        ctx_i,     # (1, n_ctx, dim)
                        suffix_i,  # (1, *, dim)
                    ],
                    dim=1,
                )
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        else:
            raise ValueError
        # print(prompts.grad)
        
        return prompts

class CustomCLIP(nn.Module):  # CLIP
    def __init__(self, args, classnames, clip_model, params):
        super().__init__()
        self.prompt_learner = PromptLearner(args, classnames, clip_model)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model, params)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype
        
        #ids = [0, 1]#, 10, 9, 8, 7]
        #self.cross_w = nn.Parameter(F.one_hot(torch.tensor(11), 12).to(self.dtype) + torch.randn(12).to(self.dtype) * 0.00001) # [num_block]
        #self.cross_w = nn.Parameter(torch.zeros(11).to(self.dtype)) # [num_block]
        #self.cross_w = nn.Parameter(F.one_hot(torch.tensor(ids), 12).to(self.dtype).sum(0)) # [num_block]


    def forward(self, image, label=None, params=None, sp_img=None, anchor_delta=None, support_prototypes=None):
        # image_features: [b, c]; text_features: [num_class, c]; label: [b]
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            prompts = self.prompt_learner()        
            tokenized_prompts = self.tokenized_prompts
            text_features = self.text_encoder(prompts, tokenized_prompts, params=params) # [num_block, num_class, c]
            params.aux_container['txt_feat'] = text_features #8
            #params.aux_container['txt_feat'] = params.aux_container['txt_block_feats'][int(params.aux_param2)] # 0-11, 11 is text_feature
            
    
            #params.aux_container['txt_feat'] = params.aux_container['txt_block_feats'][7] # 0-11, 11 is text_feature

            # image_features = self.image_encoder(image.type(self.dtype))
            image_features = self.image_encoder(image, params)
            

            if sp_img is not None:
                sp_img_feats = self.image_encoder(sp_img, params) # [B, c]
                if params.aug:
                    sp_img_feats = sp_img_feats.reshape([-1, params.test_n_way, params.n_shot, sp_img_feats.shape[-1]])
                    sp_img_feats = sp_img_feats.mean(dim=[0,2]) # [cps, c]
                else:
                    sp_img_feats = sp_img_feats.reshape([params.test_n_way, params.n_shot, sp_img_feats.shape[-1]])
                    sp_img_feats = sp_img_feats.mean(dim=1) # [cps, c]
                sp_img_feats = F.normalize(sp_img_feats, dim=-1).half()


        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        if anchor_delta is not None:
            text_features = text_features + anchor_delta.to(text_features.dtype)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            params.aux_container['txt_feat'] = text_features

        # TCE: Apply to image features
        tce_alpha = params.aux_container.get('tce_alpha', 0.0) if params else 0.0
        tce_text_features = params.aux_container.get('tce_text_features', None) if params else None
        tce_labels = params.aux_container.get('tce_labels', None) if params else None

        if tce_alpha > 0 and tce_text_features is not None:
            # image_features: [B, D], text_features: [K, D]
            img_f = image_features.float()  # [B, D]
            text_f = tce_text_features.float()  # [K, D]

            # Compute similarity to all classes
            sim = torch.matmul(img_f, text_f.t())  # [B, K]

            if tce_labels is not None:
                # Support set: use known labels
                target_class = tce_labels  # [B]
                sim_neg = sim.clone()
                target_mask = F.one_hot(target_class, text_f.shape[0]).bool()
                sim_neg[target_mask] = -1e9
                neg_class = sim_neg.argmax(dim=-1)  # [B]

                target_text = text_f[target_class]  # [B, D]
                neg_text = text_f[neg_class]  # [B, D]

                tce_mode = params.aux_container.get('tce_mode', 'contrast')
                if tce_mode == 'contrast':
                    enhancement_dir = target_text - neg_text
                elif tce_mode == 'prototype':
                    enhancement_dir = target_text
                else:
                    enhancement_dir = 1.5 * target_text - 0.5 * neg_text

                enhancement_dir = F.normalize(enhancement_dir, dim=-1)
                image_features = image_features + tce_alpha * enhancement_dir.to(image_features.dtype)
                image_features = F.normalize(image_features, dim=-1)

        margin_mode = getattr(params, 'margin_mode', 'none')
        if margin_mode != 'none' and support_prototypes is not None:
            orig_dtype = text_features.dtype
            with torch.no_grad():
                text_f32 = text_features.float()
                proto_f32 = support_prototypes.float()
                if margin_mode == 'maps':
                    from margin_sharpen import apply_maps
                    text_f32, _ = apply_maps(proto_f32, text_f32, params.margin_alpha)
                elif margin_mode == 'mfss':
                    from margin_sharpen import apply_mfss
                    text_f32, _ = apply_mfss(proto_f32, text_f32, params.margin_alpha, params.margin_tau)
            text_features = text_f32.to(orig_dtype)
            params.aux_container['txt_feat'] = text_features
        
        """
        if self.training:
            
            text_y_features = F.one_hot(label, text_features.shape[0]).cuda().half() @ text_features
            diff = (image_features - text_y_features).abs().detach() # [b, c]
            '''
            diff -= diff.min(1, keepdim=True)[0]
            diff /= diff.max(1, keepdim=True)[0]
            print(diff, torch.histogram(diff.float().cpu(), 10)); exit()
            image_features = image_features + torch.randn_like(image_features).cuda() * diff * 0.01
            '''
            topk_val, topk_idx = torch.topk(diff, int(params.aux_param * diff.shape[-1])) # [b, topk], [b, topk]
            topk_mask = F.one_hot(topk_idx, diff.shape[-1]).sum(dim=1).cuda() # [b, topk, c] -> [b, c]
            image_features = image_features + torch.randn_like(image_features).cuda() * topk_mask * 0.1
            
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            #text_features = text_features + torch.randn_like(text_features).cuda() * 0.1
            #text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        """


        #img_tokens = image_features[:, 1:, :]; cls_tokens = image_features[:, 0, :]
        #logit_scale = self.logit_scale.exp()
        logit_scale = 4 if params.n_shot == 5 else 2

        logits = logit_scale * image_features @ text_features.t()
        '''
        cross_w = self.cross_w
        cross_w = torch.cat([self.cross_w, torch.tensor([1.]).cuda()])
        w = cross_w.abs() / cross_w.abs().sum() # [num_block]
        all_logits = logit_scale * image_features.unsqueeze(0) @ text_features.permute(1, 2, 0) # [num_block, b, num_class]
        logits = (all_logits * w.unsqueeze(-1).unsqueeze(-1)).sum(0)
        '''

        if sp_img is not None:
            logits = logits + params.aux_param * image_features @ sp_img_feats.t() * logit_scale
        '''
        if self.training:
            txt_tokens = params.aux_container['visual_feat_map'][:, -text_features.shape[0]:, :] # [b, cps, c]
            print(torch.norm(txt_tokens, dim=-1)); exit()
            txt_tokens = F.normalize(txt_tokens, dim=-1)
            token_logits = image_features.unsqueeze(1) @ txt_tokens.permute(0, 2, 1) # [b, 1, cps]
            token_logits = token_logits.squeeze() * logit_scale
            params.aux_container['token_logits'] = token_logits       
            return token_logits
        '''
        return logits



def log(out, log_str):
    out.write(log_str + '\n')
    out.flush()
    print(log_str)


<<<<<<< Updated upstream
=======
def _extract_visual_features(model, images, params):
    params.aux_container['return_visual_tokens'] = True
    visual_outputs = model.image_encoder(images, params)
    params.aux_container.pop('return_visual_tokens', None)

    cls_features = visual_outputs['cls']
    patch_features = visual_outputs['patches']
    patch_mean_features = patch_features.mean(dim=1)

    cls_features = F.normalize(cls_features.float(), dim=-1)
    patch_mean_features = F.normalize(patch_mean_features.float(), dim=-1)
    alpha = float(params.analysis_cls_patch_alpha)
    cls_patch_mean_features = F.normalize(alpha * cls_features + (1.0 - alpha) * patch_mean_features, dim=-1)
    return cls_features, patch_mean_features, cls_patch_mean_features


def _extract_lastlayer_feature_family(model, images, params, topk_values=None, return_tokens=False):
    params.aux_container['return_visual_tokens'] = True
    visual_outputs = model.image_encoder(images, params)
    params.aux_container.pop('return_visual_tokens', None)

    cls_features = F.normalize(visual_outputs['cls'].float(), dim=-1)
    patch_features_raw = visual_outputs['patches'].float()
    patch_mean_features = F.normalize(patch_features_raw.mean(dim=1), dim=-1)
    features = {
        'cls': cls_features,
        'patch_mean': patch_mean_features,
    }
    if topk_values:
        patch_features_norm = F.normalize(patch_features_raw, dim=-1)
        similarity = (patch_features_norm * cls_features.unsqueeze(1)).sum(dim=-1)
        patch_count = patch_features_raw.shape[1]
        for k in topk_values:
            actual_k = min(int(k), int(patch_count))
            topk_indices = similarity.topk(actual_k, dim=1).indices
            gather_index = topk_indices.unsqueeze(-1).expand(-1, -1, patch_features_raw.shape[-1])
            selected_patches = torch.gather(patch_features_raw, 1, gather_index)
            features[f'top{actual_k}'] = F.normalize(selected_patches.mean(dim=1), dim=-1)
    if return_tokens:
        return features, cls_features, patch_features_raw
    return features


def _compute_topk_weighted_features(
        query_cls,
        query_patches_raw,
        text_features,
        topk,
        query_labels=None,
        deattract_weight=0.0,
        use_wrong_text_deattract=False,
        deattract_threshold=0.0):
    query_patches = F.normalize(query_patches_raw.float(), dim=-1)
    text_features = F.normalize(text_features.float(), dim=-1)
    query_cls_norm = F.normalize(query_cls.float(), dim=-1) if query_cls is not None else None

    patch_count = int(query_patches.shape[1])
    actual_k = min(int(topk), patch_count)

    if query_cls_norm is not None:
        cls_similarity = (query_patches * query_cls_norm.unsqueeze(1)).sum(dim=-1)
        topk_indices = cls_similarity.topk(actual_k, dim=1).indices
    else:
        topk_indices = torch.arange(actual_k, device=query_patches.device).unsqueeze(0).expand(query_patches.shape[0], -1)

    gather_index = topk_indices.unsqueeze(-1).expand(-1, -1, query_patches_raw.shape[-1])
    selected_raw = torch.gather(query_patches_raw.float(), 1, gather_index)
    selected = F.normalize(selected_raw, dim=-1)

    text_sim = torch.matmul(selected, text_features.t())

    if use_wrong_text_deattract and query_labels is not None:
        labels_tensor = torch.as_tensor(query_labels, device=text_sim.device, dtype=torch.long)
        pred_class = text_sim.argmax(dim=-1)
        pred_sim = text_sim.gather(2, pred_class.unsqueeze(-1)).squeeze(-1)
        labels_expanded = labels_tensor.view(-1, 1, 1).expand(-1, actual_k, 1)
        correct_sim = text_sim.gather(2, labels_expanded).squeeze(-1)
        margin = pred_sim - correct_sim
        deattract_weight = min(max(float(deattract_weight), 0.0), 1.0)
        deattract_threshold = max(float(deattract_threshold), 0.0)
        weights = 1.0 - deattract_weight * torch.clamp(margin - deattract_threshold, min=0.0)
        weights = weights.clamp(min=1e-6)
    else:
        weights = torch.ones_like(selected[..., 0])

    weighted = (selected_raw * weights.unsqueeze(-1)).sum(dim=1)
    denom = weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
    result = F.normalize(weighted / denom, dim=-1)

    return result


def _compute_support_consistent_topk_query_features(
        query_cls,
        query_patches_raw,
        support_cls,
        text_features,
        n_way,
        n_support,
        topk,
        disagree_weight):
    text_features = F.normalize(text_features.float(), dim=-1)
    support_cls = F.normalize(support_cls.float(), dim=-1)
    query_cls = F.normalize(query_cls.float(), dim=-1)
    query_patches = F.normalize(query_patches_raw.float(), dim=-1)
    support_prototypes = _build_class_prototypes(support_cls, n_way, n_support)

    patch_count = int(query_patches.shape[1])
    actual_k = min(int(topk), patch_count)
    cls_similarity = (query_patches * query_cls.unsqueeze(1)).sum(dim=-1)
    topk_indices = cls_similarity.topk(actual_k, dim=1).indices
    gather_index = topk_indices.unsqueeze(-1).expand(-1, -1, query_patches_raw.shape[-1])
    selected_raw = torch.gather(query_patches_raw.float(), 1, gather_index)
    selected = F.normalize(selected_raw, dim=-1)

    text_pred = torch.matmul(selected, text_features.t()).argmax(dim=-1)
    support_pred = torch.matmul(selected, support_prototypes.t()).argmax(dim=-1)
    agree = text_pred == support_pred
    disagree_weight = min(max(float(disagree_weight), 0.0), 1.0)
    weights = torch.where(
        agree,
        torch.ones_like(selected[..., 0]),
        torch.full_like(selected[..., 0], disagree_weight),
    )
    weighted = (selected_raw * weights.unsqueeze(-1)).sum(dim=1)
    denom = weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
    return F.normalize(weighted / denom, dim=-1)


def _extract_layerwise_visual_features(model, images, params):
    params.aux_container['return_layerwise_visual_tokens'] = True
    visual_outputs = model.image_encoder(images, params)
    params.aux_container.pop('return_layerwise_visual_tokens', None)

    layerwise_cls_raw = visual_outputs['layerwise_cls'].float()
    layerwise_patches_raw = visual_outputs['layerwise_patches'].float()
    layerwise_cls = F.normalize(layerwise_cls_raw, dim=-1)
    layerwise_patch_mean = F.normalize(layerwise_patches_raw.mean(dim=2), dim=-1)
    return layerwise_cls, layerwise_patch_mean, layerwise_patches_raw


def _parse_topk_list(params):
    values = []
    for chunk in str(params.analysis_layerwise_topk_list).split(','):
        chunk = chunk.strip()
        if not chunk:
            continue
        value = int(chunk)
        if value <= 0:
            continue
        values.append(value)
    if not values:
        return [1, 4, 8, 16]
    return sorted(set(values))


def _parse_representation_list(params):
    values = []
    for chunk in str(params.analysis_representation_list).split(','):
        chunk = chunk.strip()
        if chunk:
            values.append(chunk)
    return values or ['cls', 'top4']


def _filter_feature_family(feature_dict, representation_names):
    selected = {}
    for name in representation_names:
        if name in feature_dict:
            selected[name] = feature_dict[name]
    return selected


def _compute_layerwise_topk_patch_features(layerwise_cls, layerwise_patches_raw, topk_values):
    layerwise_patch_norm = F.normalize(layerwise_patches_raw, dim=-1)
    similarity = (layerwise_patch_norm * layerwise_cls.unsqueeze(2)).sum(dim=-1)
    topk_features = {}
    patch_count = layerwise_patches_raw.shape[2]
    for k in topk_values:
        actual_k = min(int(k), int(patch_count))
        topk_indices = similarity.topk(actual_k, dim=2).indices
        gather_index = topk_indices.unsqueeze(-1).expand(-1, -1, -1, layerwise_patches_raw.shape[-1])
        selected_patches = torch.gather(layerwise_patches_raw, 2, gather_index)
        topk_features[k] = F.normalize(selected_patches.mean(dim=2), dim=-1)
    return topk_features


def _build_text_features(model, params):
    prompts = model.prompt_learner()
    tokenized_prompts = model.tokenized_prompts
    text_features = model.text_encoder(prompts, tokenized_prompts, params=params)
    params.aux_container['txt_feat'] = text_features
    return F.normalize(text_features.float(), dim=-1)


def _compute_logits(image_features, text_features, logit_scale):
    return logit_scale * image_features @ text_features.t()


def _append_cls_patch_analysis(params, dataset, rows):
    if not rows:
        return

    out_dir = os.path.join(params.analysis_out_dir, dataset)
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(
        out_dir,
        f'{params.analysis_tag}_shot{params.n_shot}_seed{params.seed}.csv'
    )
    file_exists = os.path.exists(out_file)
    with open(out_file, 'a', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def _append_layerwise_cls_patch_analysis(params, dataset, rows):
    if not rows:
        return

    out_dir = os.path.join(params.analysis_out_dir, dataset)
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(
        out_dir,
        f'{params.analysis_tag}_layerwise_shot{params.n_shot}_seed{params.seed}.csv'
    )
    file_exists = os.path.exists(out_file)
    with open(out_file, 'a', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def _append_proto_stats_analysis(params, dataset, rows):
    if not rows:
        return

    out_dir = os.path.join(params.analysis_out_dir, dataset)
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(
        out_dir,
        f'{params.analysis_tag}_proto_stats_shot{params.n_shot}_seed{params.seed}.csv'
    )
    file_exists = os.path.exists(out_file)
    with open(out_file, 'a', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def _append_confusion_pair_analysis(params, dataset, rows):
    if not rows:
        return

    out_dir = os.path.join(params.analysis_out_dir, dataset)
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(
        out_dir,
        f'{params.analysis_tag}_confusion_pairs_shot{params.n_shot}_seed{params.seed}.csv'
    )
    file_exists = os.path.exists(out_file)
    with open(out_file, 'a', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def _append_patch_text_overlap_analysis(params, dataset, rows):
    if not rows:
        return

    out_dir = os.path.join(params.analysis_out_dir, dataset)
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(
        out_dir,
        f'{params.analysis_tag}_patch_text_overlap_shot{params.n_shot}_seed{params.seed}.csv'
    )
    file_exists = os.path.exists(out_file)
    with open(out_file, 'a', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def _append_patch_learning_dynamics_analysis(params, dataset, rows):
    if not rows:
        return

    out_dir = os.path.join(params.analysis_out_dir, dataset)
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(
        out_dir,
        f'{params.analysis_tag}_patch_learning_dynamics_shot{params.n_shot}_seed{params.seed}.csv'
    )
    file_exists = os.path.exists(out_file)
    with open(out_file, 'a', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def _append_semantic_drift_analysis(params, dataset, rows):
    if not rows:
        return

    out_dir = os.path.join(params.analysis_out_dir, dataset)
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(
        out_dir,
        f'{params.analysis_tag}_semantic_drift_shot{params.n_shot}_seed{params.seed}.csv'
    )
    file_exists = os.path.exists(out_file)
    with open(out_file, 'a', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def _append_token_attribution_analysis(params, dataset, rows):
    if not rows:
        return
    out_dir = os.path.join(params.analysis_out_dir, dataset)
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(
        out_dir,
        f'{params.analysis_tag}_token_attribution_shot{params.n_shot}_seed{params.seed}.csv'
    )
    file_exists = os.path.exists(out_file)
    with open(out_file, 'a', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def _append_token_pair_attribution_analysis(params, dataset, rows):
    if not rows:
        return
    out_dir = os.path.join(params.analysis_out_dir, dataset)
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(
        out_dir,
        f'{params.analysis_tag}_token_pair_attribution_shot{params.n_shot}_seed{params.seed}.csv'
    )
    file_exists = os.path.exists(out_file)
    with open(out_file, 'a', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def _safe_ratio(numerators, denominators):
    ratios = []
    for numerator, denominator in zip(numerators, denominators):
        if denominator > 0:
            ratios.append(float(numerator) / float(denominator))
    return float(np.mean(ratios)) if ratios else 0.0


def _compute_patch_text_overlap_rows(
        layerwise_cls,
        layerwise_patches_raw,
        text_features,
        split,
        episode,
        dataset,
        params,
        topk_values):
    rows = []
    top_ratio = min(max(float(params.analysis_patch_text_top_ratio), 0.0), 1.0)
    if top_ratio <= 0.0:
        return rows

    text_features = F.normalize(text_features.float(), dim=-1)
    n_way = int(text_features.shape[0])
    layer_count = int(layerwise_cls.shape[0])
    batch_size = int(layerwise_cls.shape[1])
    patch_count = int(layerwise_patches_raw.shape[2])
    text_top_count = max(1, int(np.ceil(patch_count * top_ratio)))
    cls_top_values = sorted(set([1, 4, 8] + [int(k) for k in topk_values if int(k) > 0]))

    for layer_idx in range(layer_count):
        cls_features = F.normalize(layerwise_cls[layer_idx].float(), dim=-1)
        patch_features = F.normalize(layerwise_patches_raw[layer_idx].float(), dim=-1)
        cls_similarity = (patch_features * cls_features.unsqueeze(1)).sum(dim=-1)
        text_similarity = torch.einsum('bpd,cd->bpc', patch_features, text_features)

        text_top_indices = text_similarity.transpose(1, 2).topk(text_top_count, dim=2).indices
        text_binary = torch.zeros(
            batch_size,
            n_way,
            patch_count,
            device=text_similarity.device,
            dtype=torch.float32,
        )
        text_binary.scatter_(2, text_top_indices, 1.0)
        sum_scores = text_binary.sum(dim=1)
        sum5_mask = sum_scores == n_way
        sum1_mask = sum_scores == 1
        sum0_mask = sum_scores == 0
        selected_mask = sum_scores > 0

        row = {
            'episode': episode,
            'dataset': dataset,
            'shot': params.n_shot,
            'seed': params.seed,
            'split': split,
            'layer': layer_idx + 1,
            'patch_count': patch_count,
            'text_top_ratio': round(top_ratio, 6),
            'text_top_count': text_top_count,
            'sum5_patch_rate': round(float(sum5_mask.float().mean().item()), 6),
            'sum1_patch_rate': round(float(sum1_mask.float().mean().item()), 6),
            'sum0_patch_rate': round(float(sum0_mask.float().mean().item()), 6),
            'text_selected_patch_rate': round(float(selected_mask.float().mean().item()), 6),
            'sum_score_mean': round(float(sum_scores.float().mean().item()), 6),
            'sum_score_std': round(float(sum_scores.float().std(unbiased=False).item()), 6),
            'cls_sim_mean': round(float(cls_similarity.mean().item()), 6),
            'cls_sim_max_minus_mean': round(float((cls_similarity.max(dim=1).values - cls_similarity.mean(dim=1)).mean().item()), 6),
        }

        for cls_top_k in cls_top_values:
            actual_k = min(cls_top_k, patch_count)
            cls_top_indices = cls_similarity.topk(actual_k, dim=1).indices
            cls_top_mask = torch.zeros(batch_size, patch_count, device=cls_similarity.device, dtype=torch.bool)
            cls_top_mask.scatter_(1, cls_top_indices, True)
            selected_sum_scores = torch.gather(sum_scores, 1, cls_top_indices)

            cls_top_sum5 = cls_top_mask & sum5_mask
            cls_top_sum1 = cls_top_mask & sum1_mask
            cls_top_selected = cls_top_mask & selected_mask

            cls_counts = cls_top_mask.sum(dim=1).detach().cpu().tolist()
            sum5_counts = sum5_mask.sum(dim=1).detach().cpu().tolist()
            sum1_counts = sum1_mask.sum(dim=1).detach().cpu().tolist()
            cls_sum5_intersections = cls_top_sum5.sum(dim=1).detach().cpu().tolist()
            cls_sum1_intersections = cls_top_sum1.sum(dim=1).detach().cpu().tolist()
            cls_sum5_unions = (cls_top_mask | sum5_mask).sum(dim=1).detach().cpu().tolist()
            cls_sum1_unions = (cls_top_mask | sum1_mask).sum(dim=1).detach().cpu().tolist()

            prefix = f'cls_top{actual_k}'
            row[f'{prefix}_sum_mean'] = round(float(selected_sum_scores.float().mean().item()), 6)
            row[f'{prefix}_sum5_rate'] = round(float((selected_sum_scores == n_way).float().mean().item()), 6)
            row[f'{prefix}_sum1_rate'] = round(float((selected_sum_scores == 1).float().mean().item()), 6)
            row[f'{prefix}_sum0_rate'] = round(float((selected_sum_scores == 0).float().mean().item()), 6)
            row[f'{prefix}_text_selected_rate'] = round(float((selected_sum_scores > 0).float().mean().item()), 6)
            row[f'{prefix}_over_sum5_recall'] = round(_safe_ratio(cls_sum5_intersections, sum5_counts), 6)
            row[f'{prefix}_over_sum1_recall'] = round(_safe_ratio(cls_sum1_intersections, sum1_counts), 6)
            row[f'{prefix}_sum5_jaccard'] = round(_safe_ratio(cls_sum5_intersections, cls_sum5_unions), 6)
            row[f'{prefix}_sum1_jaccard'] = round(_safe_ratio(cls_sum1_intersections, cls_sum1_unions), 6)
            row[f'{prefix}_selected_text_recall'] = round(
                _safe_ratio(
                    cls_top_selected.sum(dim=1).detach().cpu().tolist(),
                    selected_mask.sum(dim=1).detach().cpu().tolist(),
                ),
                6,
            )

        rows.append(row)
    return rows


def _patch_group_metric_means(cls_features, patch_features_raw, text_features, top_ratio, topk_values):
    metrics = {}
    text_features = F.normalize(text_features.float(), dim=-1)
    cls_features = F.normalize(cls_features.float(), dim=-1)
    patch_features = F.normalize(patch_features_raw.float(), dim=-1)
    patch_norms = patch_features_raw.float().norm(dim=-1)

    batch_size = int(cls_features.shape[0])
    patch_count = int(patch_features.shape[1])
    n_way = int(text_features.shape[0])
    text_top_count = max(1, int(np.ceil(patch_count * top_ratio)))
    cls_similarity = (patch_features * cls_features.unsqueeze(1)).sum(dim=-1)
    text_similarity = torch.einsum('bpd,cd->bpc', patch_features, text_features)
    text_max_similarity = text_similarity.max(dim=2).values
    text_mean_similarity = text_similarity.mean(dim=2)

    text_top_indices = text_similarity.transpose(1, 2).topk(text_top_count, dim=2).indices
    text_binary = torch.zeros(batch_size, n_way, patch_count, device=text_similarity.device, dtype=torch.float32)
    text_binary.scatter_(2, text_top_indices, 1.0)
    sum_scores = text_binary.sum(dim=1)

    group_masks = {
        'sum5': sum_scores == n_way,
        'sum1': sum_scores == 1,
        'sum0': sum_scores == 0,
        'text_selected': sum_scores > 0,
    }
    cls_top_values = sorted(set([1, 4, 8] + [int(k) for k in topk_values if int(k) > 0]))
    for cls_top_k in cls_top_values:
        actual_k = min(cls_top_k, patch_count)
        cls_top_indices = cls_similarity.topk(actual_k, dim=1).indices
        cls_top_mask = torch.zeros(batch_size, patch_count, device=cls_similarity.device, dtype=torch.bool)
        cls_top_mask.scatter_(1, cls_top_indices, True)
        group_masks[f'cls_top{actual_k}'] = cls_top_mask

    for group_name, mask in group_masks.items():
        metrics[f'{group_name}_patch_rate'] = float(mask.float().mean().item())
        metrics[f'{group_name}_norm_mean'] = _masked_mean(patch_norms.reshape(-1), mask.reshape(-1))
        metrics[f'{group_name}_cls_sim_mean'] = _masked_mean(cls_similarity.reshape(-1), mask.reshape(-1))
        metrics[f'{group_name}_text_max_sim_mean'] = _masked_mean(text_max_similarity.reshape(-1), mask.reshape(-1))
        metrics[f'{group_name}_text_mean_sim_mean'] = _masked_mean(text_mean_similarity.reshape(-1), mask.reshape(-1))
        metrics[f'{group_name}_sum_score_mean'] = _masked_mean(sum_scores.float().reshape(-1), mask.reshape(-1))
    return metrics


def _fixed_pre_cls_top_metric_means(pre_cls, pre_patches_raw, post_cls, post_patches_raw, text_features, top_ratio, topk_values):
    metrics = {}
    text_features = F.normalize(text_features.float(), dim=-1)
    pre_cls = F.normalize(pre_cls.float(), dim=-1)
    post_cls = F.normalize(post_cls.float(), dim=-1)
    pre_patches = F.normalize(pre_patches_raw.float(), dim=-1)
    post_patches = F.normalize(post_patches_raw.float(), dim=-1)
    pre_patch_norms = pre_patches_raw.float().norm(dim=-1)
    post_patch_norms = post_patches_raw.float().norm(dim=-1)

    patch_count = int(pre_patches.shape[1])
    cls_top_values = sorted(set([1, 4, 8] + [int(k) for k in topk_values if int(k) > 0]))
    pre_cls_similarity = (pre_patches * pre_cls.unsqueeze(1)).sum(dim=-1)
    post_cls_similarity = (post_patches * post_cls.unsqueeze(1)).sum(dim=-1)
    pre_cross_cls_similarity = (post_patches * pre_cls.unsqueeze(1)).sum(dim=-1)
    post_text_similarity = torch.einsum('bpd,cd->bpc', post_patches, text_features)
    post_text_max_similarity = post_text_similarity.max(dim=2).values
    post_text_mean_similarity = post_text_similarity.mean(dim=2)
    post_text_top_count = max(1, int(np.ceil(patch_count * top_ratio)))
    post_text_top_indices = post_text_similarity.transpose(1, 2).topk(post_text_top_count, dim=2).indices
    post_text_binary = torch.zeros(
        post_patches.shape[0],
        text_features.shape[0],
        patch_count,
        device=post_patches.device,
        dtype=torch.float32,
    )
    post_text_binary.scatter_(2, post_text_top_indices, 1.0)
    post_sum_scores = post_text_binary.sum(dim=1)

    for cls_top_k in cls_top_values:
        actual_k = min(cls_top_k, patch_count)
        fixed_indices = pre_cls_similarity.topk(actual_k, dim=1).indices
        pre_norm = torch.gather(pre_patch_norms, 1, fixed_indices)
        post_norm = torch.gather(post_patch_norms, 1, fixed_indices)
        pre_cls_sim = torch.gather(pre_cls_similarity, 1, fixed_indices)
        post_cls_sim = torch.gather(post_cls_similarity, 1, fixed_indices)
        pre_cross_cls_sim = torch.gather(pre_cross_cls_similarity, 1, fixed_indices)
        post_text_max = torch.gather(post_text_max_similarity, 1, fixed_indices)
        post_text_mean = torch.gather(post_text_mean_similarity, 1, fixed_indices)
        post_sum = torch.gather(post_sum_scores, 1, fixed_indices)

        prefix = f'fixed_pre_cls_top{actual_k}'
        metrics[f'{prefix}_pre_norm_mean'] = float(pre_norm.mean().item())
        metrics[f'{prefix}_post_norm_mean'] = float(post_norm.mean().item())
        metrics[f'{prefix}_delta_norm_mean'] = float((post_norm - pre_norm).mean().item())
        metrics[f'{prefix}_pre_cls_sim_mean'] = float(pre_cls_sim.mean().item())
        metrics[f'{prefix}_post_cls_sim_mean'] = float(post_cls_sim.mean().item())
        metrics[f'{prefix}_delta_cls_sim_mean'] = float((post_cls_sim - pre_cls_sim).mean().item())
        metrics[f'{prefix}_post_vs_pre_cls_sim_mean'] = float(pre_cross_cls_sim.mean().item())
        metrics[f'{prefix}_delta_vs_pre_cls_sim_mean'] = float((pre_cross_cls_sim - pre_cls_sim).mean().item())
        metrics[f'{prefix}_post_text_max_sim_mean'] = float(post_text_max.mean().item())
        metrics[f'{prefix}_post_text_mean_sim_mean'] = float(post_text_mean.mean().item())
        metrics[f'{prefix}_post_sum_score_mean'] = float(post_sum.float().mean().item())
        metrics[f'{prefix}_post_sum5_rate'] = float((post_sum == text_features.shape[0]).float().mean().item())
        metrics[f'{prefix}_post_sum1_rate'] = float((post_sum == 1).float().mean().item())
        metrics[f'{prefix}_post_sum0_rate'] = float((post_sum == 0).float().mean().item())
    return metrics


def _compute_patch_learning_dynamics_rows(
        pre_state,
        post_state,
        text_features,
        split,
        episode,
        dataset,
        params,
        topk_values):
    rows = []
    top_ratio = min(max(float(params.analysis_patch_text_top_ratio), 0.0), 1.0)
    if top_ratio <= 0.0:
        return rows

    pre_cls, pre_patches = pre_state
    post_cls, post_patches = post_state
    layer_count = int(pre_cls.shape[0])
    for layer_idx in range(layer_count):
        pre_metrics = _patch_group_metric_means(
            pre_cls[layer_idx],
            pre_patches[layer_idx],
            text_features,
            top_ratio,
            topk_values,
        )
        post_metrics = _patch_group_metric_means(
            post_cls[layer_idx],
            post_patches[layer_idx],
            text_features,
            top_ratio,
            topk_values,
        )
        fixed_pre_cls_metrics = _fixed_pre_cls_top_metric_means(
            pre_cls[layer_idx],
            pre_patches[layer_idx],
            post_cls[layer_idx],
            post_patches[layer_idx],
            text_features,
            top_ratio,
            topk_values,
        )
        row = {
            'episode': episode,
            'dataset': dataset,
            'shot': params.n_shot,
            'seed': params.seed,
            'split': split,
            'layer': layer_idx + 1,
            'text_top_ratio': round(top_ratio, 6),
        }
        for key in sorted(pre_metrics.keys()):
            pre_value = pre_metrics[key]
            post_value = post_metrics.get(key, 0.0)
            row[f'pre_{key}'] = round(float(pre_value), 6)
            row[f'post_{key}'] = round(float(post_value), 6)
            row[f'delta_{key}'] = round(float(post_value - pre_value), 6)
        for key, value in sorted(fixed_pre_cls_metrics.items()):
            row[key] = round(float(value), 6)
        rows.append(row)
    return rows


def _compute_semantic_drift_rows(
        pre_state,
        post_state,
        text_features,
        patch_labels,
        split,
        episode,
        dataset,
        params,
        topk):
    """
    追踪finetune前后每个patch的语义漂移方向

    pre_state: (cls_features, patches) - finetune前的特征
    post_state: (cls_features, patches) - finetune后的特征
    text_features: [n_way, dim] - 类别文本特征
    patch_labels: [batch] - 每个patch对应的真实类别索引
    split: 'support' or 'query'
    """
    rows = []

    pre_cls, pre_patches = pre_state
    post_cls, post_patches = post_state

    if pre_patches.dim() == 4:
        pre_patches = pre_patches[-1]
        post_patches = post_patches[-1]

    pre_patches_norm = F.normalize(pre_patches.float(), dim=-1)
    post_patches_norm = F.normalize(post_patches.float(), dim=-1)
    text_norm = F.normalize(text_features.float(), dim=-1)
    print(f"[DEBUG] _compute_semantic_drift_rows: pre_patches={pre_patches.shape}, post_patches={post_patches.shape}, text={text_norm.shape}")

    pre_sim = torch.matmul(pre_patches_norm, text_norm.t())
    post_sim = torch.matmul(post_patches_norm, text_norm.t())
    print(f"[DEBUG] pre_sim={pre_sim.shape}, post_sim={post_sim.shape}")

    batch_size = pre_sim.shape[0]
    n_way = text_norm.shape[0]

    for i in range(batch_size):
        true_label = patch_labels[i] if isinstance(patch_labels[i], int) else patch_labels[i].item()

        pre_row = pre_sim[i]
        post_row = post_sim[i]
        print(f"[DEBUG] i={i}, true_label={true_label}, pre_row={pre_row.shape}, post_row={post_row.shape}")

        pre_correct = pre_row[true_label].item()
        post_correct = post_row[true_label].item()

        mask_wrong = torch.ones(n_way, dtype=torch.bool, device=pre_sim.device)
        mask_wrong[true_label] = False
        pre_wrong_max = pre_row[mask_wrong].max().item()
        post_wrong_max = post_row[mask_wrong].max().item()

        delta_correct = post_correct - pre_correct
        delta_wrong = post_wrong_max - pre_wrong_max
        delta_margin = (post_correct - post_wrong_max) - (pre_correct - pre_wrong_max)

        if delta_margin > 0.05:
            drift_type = 'positive'
        elif delta_margin < -0.05:
            drift_type = 'negative'
        else:
            drift_type = 'stable'

        wrong_class_pre = pre_row[mask_wrong].argmax().item()
        wrong_class_post = post_row[mask_wrong].argmax().item()

        row = {
            'episode': episode,
            'dataset': dataset,
            'shot': params.n_shot,
            'seed': params.seed,
            'split': split,
            'sample_idx': i,
            'true_label': true_label,
            'pre_correct_sim': round(pre_correct, 6),
            'post_correct_sim': round(post_correct, 6),
            'delta_correct': round(delta_correct, 6),
            'pre_wrong_max_sim': round(pre_wrong_max, 6),
            'post_wrong_max_sim': round(post_wrong_max, 6),
            'delta_wrong': round(delta_wrong, 6),
            'pre_margin': round(pre_correct - pre_wrong_max, 6),
            'post_margin': round(post_correct - post_wrong_max, 6),
            'delta_margin': round(delta_margin, 6),
            'drift_type': drift_type,
            'wrong_class_pre': wrong_class_pre,
            'wrong_class_post': wrong_class_post,
            'pred_changed': int(wrong_class_pre != wrong_class_post),
        }
        rows.append(row)

    return rows
    if patch_mask is None:
        if sample_mask.any():
            return float(values[sample_mask].mean().item())
        return 0.0
    combined_mask = sample_mask.unsqueeze(1) & patch_mask
    if combined_mask.any():
        return float(values[combined_mask].mean().item())
    return 0.0


def _masked_patch_rate(sample_mask, condition):
    if sample_mask.any():
        return float(condition[sample_mask].float().mean().item())
    return 0.0


def _save_wrong_patch_visualization(
        query_cls,
        query_patches,
        support_cls,
        support_patches,
        text_features,
        query_labels,
        episode,
        dataset,
        params,
        query_images,
        n_way,
        n_support,
        topk=4):
    text_features = F.normalize(text_features.float(), dim=-1)
    query_cls = F.normalize(query_cls.float(), dim=-1)
    query_patches = F.normalize(query_patches.float(), dim=-1)
    support_cls = F.normalize(support_cls.float(), dim=-1)
    support_prototypes = _build_class_prototypes(support_cls, n_way, n_support)

    proto_scores = torch.matmul(query_cls, support_prototypes.t())
    predictions = proto_scores.argmax(dim=1)
    labels = torch.as_tensor(query_labels, device=query_cls.device, dtype=torch.long)
    error_mask = predictions != labels

    if not error_mask.any():
        return

    patch_count = int(query_patches.shape[1])
    actual_k = min(int(topk), patch_count)
    cls_similarity = (query_patches * query_cls.unsqueeze(1)).sum(dim=-1)
    topk_indices = cls_similarity.topk(actual_k, dim=1).indices

    text_sim = torch.matmul(query_patches, text_features.t())
    pred_class = text_sim.argmax(dim=-1)
    pred_sim = text_sim.gather(2, pred_class.unsqueeze(-1)).squeeze(-1)
    labels_expanded = labels.view(-1, 1, 1).expand(-1, patch_count, 1)
    correct_sim = text_sim.gather(2, labels_expanded).squeeze(-1)
    margin = pred_sim - correct_sim

    out_dir = os.path.join(params.analysis_out_dir, dataset, 'wrong_patch_viz')
    os.makedirs(out_dir, exist_ok=True)

    for sample_idx in range(query_cls.shape[0]):
        if not error_mask[sample_idx]:
            continue
        true_label = labels[sample_idx].item()
        pred_label = predictions[sample_idx].item()
        img_tensor = query_images[sample_idx]
        img_np = img_tensor.cpu().numpy().transpose(1, 2, 0)
        img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)

        h, w = 224, 224
        patch_h = h // 14
        patch_w = w // 14

        sample_topk_idx = topk_indices[sample_idx]
        sample_margin = margin[sample_idx]

        wrong_attracted_mask = sample_margin > 0.05

        viz_data = {
            'episode': episode,
            'sample_idx': sample_idx,
            'true_label': true_label,
            'pred_label': pred_label,
            'topk_patch_indices': sample_topk_idx.cpu().tolist(),
            'topk_patch_margin': sample_margin[sample_topk_idx].cpu().tolist(),
            'wrong_attracted_count': int(wrong_attracted_mask[sample_topk_idx].sum().item()),
            'total_patches_high_margin': int((sample_margin > 0.05).sum().item()),
            'cls_proto_margin': float(proto_scores[sample_idx, pred_label] - proto_scores[sample_idx, true_label]),
        }

        img_hwc = (img_np * 255).astype(np.uint8)
        pil_img = None

        viz_path = os.path.join(out_dir, f'episode{episode}_sample{sample_idx}_true{true_label}_pred{pred_label}.npz')
        np.savez_compressed(
            viz_path,
            image=img_np,
            topk_indices=sample_topk_idx.cpu().numpy(),
            topk_margin=sample_margin[sample_topk_idx].cpu().numpy(),
            wrong_attracted_mask=wrong_attracted_mask[sample_topk_idx].cpu().numpy(),
            margin_map=sample_margin.cpu().numpy(),
            cls_similarity_map=cls_similarity[sample_idx].cpu().numpy(),
        )


def _masked_patch_fraction(sample_mask, numerator_mask, denominator_mask):
    denominator = sample_mask.unsqueeze(1) & denominator_mask
    if denominator.any():
        numerator = denominator & numerator_mask
        return float(numerator.float().sum().item() / denominator.float().sum().item())
    return 0.0


def _compute_token_attribution_rows(
        pre_state,
        post_state,
        support_post_cls,
        text_features,
        query_labels,
        episode,
        dataset,
        params,
        topk_values,
        n_way,
        n_support):
    rows = []
    top_ratio = min(max(float(params.analysis_patch_text_top_ratio), 0.0), 1.0)
    if top_ratio <= 0.0:
        return rows

    pre_cls, pre_patches = pre_state
    post_cls, post_patches = post_state
    text_features = F.normalize(text_features.float(), dim=-1)
    labels = torch.as_tensor(query_labels, device=text_features.device, dtype=torch.long)

    support_last_cls = F.normalize(support_post_cls[-1].float(), dim=-1)
    query_last_cls = F.normalize(post_cls[-1].float(), dim=-1)
    prototypes = _build_class_prototypes(support_last_cls, n_way, n_support)
    proto_scores = torch.matmul(query_last_cls, prototypes.t())
    proto_parts = _score_decomposition(proto_scores, labels)
    error_mask = proto_parts['error_mask']
    correct_mask = proto_parts['correct_mask']
    wrong_labels = proto_parts['predictions']
    best_wrong_labels = proto_parts['best_wrong_labels']
    wrong_labels = torch.where(error_mask, wrong_labels, best_wrong_labels)

    patch_count = int(post_patches.shape[2])
    text_top_count = max(1, int(np.ceil(patch_count * top_ratio)))
    cls_top_values = sorted(set([1, 4] + [int(k) for k in topk_values if int(k) > 0]))
    phases = [('pre', pre_cls, pre_patches), ('post', post_cls, post_patches)]

    for phase, layerwise_cls, layerwise_patches in phases:
        layer_count = int(layerwise_cls.shape[0])
        for layer_idx in range(layer_count):
            cls_features = F.normalize(layerwise_cls[layer_idx].float(), dim=-1)
            patch_features = F.normalize(layerwise_patches[layer_idx].float(), dim=-1)
            cls_similarity = (patch_features * cls_features.unsqueeze(1)).sum(dim=-1)
            text_similarity = torch.einsum('bpd,cd->bpc', patch_features, text_features)
            correct_patch_text = text_similarity.gather(
                2,
                labels.view(-1, 1, 1).expand(-1, patch_count, 1),
            ).squeeze(2)
            wrong_patch_text = text_similarity.gather(
                2,
                wrong_labels.view(-1, 1, 1).expand(-1, patch_count, 1),
            ).squeeze(2)
            wrong_minus_correct = wrong_patch_text - correct_patch_text

            wrong_text_top_indices = wrong_patch_text.topk(text_top_count, dim=1).indices
            wrong_text_top_mask = torch.zeros_like(wrong_patch_text, dtype=torch.bool)
            wrong_text_top_mask.scatter_(1, wrong_text_top_indices, True)
            wrong_text_wins = wrong_minus_correct > 0

            row = {
                'episode': episode,
                'dataset': dataset,
                'shot': params.n_shot,
                'seed': params.seed,
                'phase': phase,
                'layer': layer_idx + 1,
                'patch_count': patch_count,
                'text_top_ratio': round(top_ratio, 6),
                'text_top_count': text_top_count,
                'prototype_error_rate': round(float(error_mask.float().mean().item()), 6),
                'all_patch_wrong_margin_error_mean': round(_masked_patch_mean(wrong_minus_correct, error_mask), 6),
                'all_patch_wrong_margin_correct_mean': round(_masked_patch_mean(wrong_minus_correct, correct_mask), 6),
                'wrong_text_top_wrong_margin_error_mean': round(_masked_patch_mean(wrong_minus_correct, error_mask, wrong_text_top_mask), 6),
                'wrong_text_top_wrong_win_error_rate': round(_masked_patch_rate(error_mask, wrong_text_wins & wrong_text_top_mask), 6),
                'wrong_text_top_cls_sim_error_mean': round(_masked_patch_mean(cls_similarity, error_mask, wrong_text_top_mask), 6),
            }

            for cls_top_k in cls_top_values:
                actual_k = min(cls_top_k, patch_count)
                cls_top_indices = cls_similarity.topk(actual_k, dim=1).indices
                cls_top_mask = torch.zeros_like(cls_similarity, dtype=torch.bool)
                cls_top_mask.scatter_(1, cls_top_indices, True)
                overlap = cls_top_mask & wrong_text_top_mask
                prefix = f'cls_top{actual_k}'
                row[f'{prefix}_wrong_margin_error_mean'] = round(_masked_patch_mean(wrong_minus_correct, error_mask, cls_top_mask), 6)
                row[f'{prefix}_wrong_margin_correct_mean'] = round(_masked_patch_mean(wrong_minus_correct, correct_mask, cls_top_mask), 6)
                row[f'{prefix}_wrong_win_error_rate'] = round(_masked_patch_rate(error_mask, wrong_text_wins & cls_top_mask), 6)
                row[f'{prefix}_wrong_win_within_top_error_rate'] = round(
                    _masked_patch_fraction(error_mask, wrong_text_wins, cls_top_mask),
                    6,
                )
                row[f'{prefix}_wrong_text_top_overlap_error_rate'] = round(_masked_patch_rate(error_mask, overlap), 6)
                row[f'{prefix}_wrong_text_top_overlap_correct_rate'] = round(_masked_patch_rate(correct_mask, overlap), 6)
                row[f'{prefix}_wrong_text_top_overlap_within_top_error_rate'] = round(
                    _masked_patch_fraction(error_mask, wrong_text_top_mask, cls_top_mask),
                    6,
                )
                row[f'{prefix}_wrong_text_top_overlap_within_top_correct_rate'] = round(
                    _masked_patch_fraction(correct_mask, wrong_text_top_mask, cls_top_mask),
                    6,
                )
                row[f'{prefix}_cls_sim_error_mean'] = round(_masked_patch_mean(cls_similarity, error_mask, cls_top_mask), 6)
                row[f'{prefix}_cls_sim_correct_mean'] = round(_masked_patch_mean(cls_similarity, correct_mask, cls_top_mask), 6)
            rows.append(row)
    return rows


def _compute_token_pair_attribution_rows(
        post_state,
        support_post_cls,
        text_features,
        query_labels,
        episode,
        dataset,
        params,
        topk_values,
        n_way,
        n_support,
        class_names=None):
    rows = []
    top_ratio = min(max(float(params.analysis_patch_text_top_ratio), 0.0), 1.0)
    if top_ratio <= 0.0:
        return rows

    post_cls, post_patches = post_state
    text_features = F.normalize(text_features.float(), dim=-1)
    labels = torch.as_tensor(query_labels, device=text_features.device, dtype=torch.long)
    support_last_cls = F.normalize(support_post_cls[-1].float(), dim=-1)
    query_last_cls = F.normalize(post_cls[-1].float(), dim=-1)
    prototypes = _build_class_prototypes(support_last_cls, n_way, n_support)
    proto_scores = torch.matmul(query_last_cls, prototypes.t())
    predictions = proto_scores.argmax(dim=1)
    error_mask = predictions != labels

    layer_idx = int(post_cls.shape[0]) - 1
    cls_features = F.normalize(post_cls[layer_idx].float(), dim=-1)
    patch_features = F.normalize(post_patches[layer_idx].float(), dim=-1)
    patch_count = int(patch_features.shape[1])
    text_top_count = max(1, int(np.ceil(patch_count * top_ratio)))
    cls_similarity = (patch_features * cls_features.unsqueeze(1)).sum(dim=-1)
    text_similarity = torch.einsum('bpd,cd->bpc', patch_features, text_features)
    correct_patch_text = text_similarity.gather(
        2,
        labels.view(-1, 1, 1).expand(-1, patch_count, 1),
    ).squeeze(2)
    pred_patch_text = text_similarity.gather(
        2,
        predictions.view(-1, 1, 1).expand(-1, patch_count, 1),
    ).squeeze(2)
    pred_minus_correct = pred_patch_text - correct_patch_text
    pred_text_top_indices = pred_patch_text.topk(text_top_count, dim=1).indices
    pred_text_top_mask = torch.zeros_like(pred_patch_text, dtype=torch.bool)
    pred_text_top_mask.scatter_(1, pred_text_top_indices, True)
    pred_text_wins = pred_minus_correct > 0

    cls_top_values = sorted(set([4] + [int(k) for k in topk_values if int(k) > 0]))
    cls_top_masks = {}
    for cls_top_k in cls_top_values:
        actual_k = min(cls_top_k, patch_count)
        cls_top_indices = cls_similarity.topk(actual_k, dim=1).indices
        cls_top_mask = torch.zeros_like(cls_similarity, dtype=torch.bool)
        cls_top_mask.scatter_(1, cls_top_indices, True)
        cls_top_masks[actual_k] = cls_top_mask

    for true_idx in range(n_way):
        true_mask = labels == true_idx
        true_count = int(true_mask.sum().item())
        if true_count == 0:
            continue
        for pred_idx in range(n_way):
            if pred_idx == true_idx:
                continue
            pair_mask = true_mask & error_mask & (predictions == pred_idx)
            error_count = int(pair_mask.sum().item())
            if error_count == 0:
                continue
            row = {
                'episode': episode,
                'dataset': dataset,
                'shot': params.n_shot,
                'seed': params.seed,
                'phase': 'post',
                'layer': layer_idx + 1,
                'true_class_idx': true_idx,
                'pred_class_idx': pred_idx,
                'true_class': class_names[true_idx] if class_names else str(true_idx),
                'pred_class': class_names[pred_idx] if class_names else str(pred_idx),
                'true_query_count': true_count,
                'pair_error_count': error_count,
                'pair_error_rate_in_true': round(float(error_count) / float(true_count), 6),
                'all_patch_pred_margin_mean': round(_masked_patch_mean(pred_minus_correct, pair_mask), 6),
                'pred_text_top_pred_margin_mean': round(_masked_patch_mean(pred_minus_correct, pair_mask, pred_text_top_mask), 6),
                'pred_text_top_cls_sim_mean': round(_masked_patch_mean(cls_similarity, pair_mask, pred_text_top_mask), 6),
            }
            for actual_k, cls_top_mask in sorted(cls_top_masks.items()):
                overlap = cls_top_mask & pred_text_top_mask
                prefix = f'cls_top{actual_k}'
                row[f'{prefix}_pred_margin_mean'] = round(_masked_patch_mean(pred_minus_correct, pair_mask, cls_top_mask), 6)
                row[f'{prefix}_pred_win_within_top_rate'] = round(
                    _masked_patch_fraction(pair_mask, pred_text_wins, cls_top_mask),
                    6,
                )
                row[f'{prefix}_pred_text_top_overlap_within_top_rate'] = round(
                    _masked_patch_fraction(pair_mask, pred_text_top_mask, cls_top_mask),
                    6,
                )
            rows.append(row)
    return rows


def _mean_pairwise_cosine(features):
    count = int(features.shape[0])
    if count <= 1:
        return 1.0
    sim = torch.matmul(features, features.t())
    mask = ~torch.eye(count, device=sim.device, dtype=torch.bool)
    return float(sim[mask].mean().item())


def _compute_intra_inter_proto_stats(feature_dict, n_way, n_support):
    stats = {}
    for name, features in feature_dict.items():
        prototypes = _build_class_prototypes(features, n_way, n_support)
        intra_values = []
        for class_idx in range(n_way):
            start = class_idx * n_support
            end = start + n_support
            class_features = features[start:end]
            intra_values.append(_mean_pairwise_cosine(class_features))

        inter_value = _mean_pairwise_cosine(prototypes)
        stats[name] = {
            'intra_class_similarity': float(np.mean(intra_values)),
            'inter_class_prototype_similarity': inter_value,
            'intra_minus_inter': float(np.mean(intra_values) - inter_value),
        }
    return stats


def _build_class_prototypes(features, n_way, n_support):
    class_chunks = []
    for class_idx in range(n_way):
        start = class_idx * n_support
        end = start + n_support
        class_features = features[start:end]
        class_chunks.append(F.normalize(class_features.mean(dim=0, keepdim=True), dim=-1))
    return torch.cat(class_chunks, dim=0)


def _correct_minus_best_wrong(scores, labels):
    labels = labels.to(scores.device)
    correct_scores = scores[torch.arange(scores.shape[0], device=scores.device), labels]
    wrong_scores = scores.masked_fill(F.one_hot(labels, scores.shape[1]).bool(), -float('inf'))
    best_wrong_scores = wrong_scores.max(dim=1).values
    return correct_scores - best_wrong_scores, correct_scores


def _score_decomposition(scores, labels):
    labels = labels.to(scores.device)
    correct_scores = scores[torch.arange(scores.shape[0], device=scores.device), labels]
    wrong_scores = scores.masked_fill(F.one_hot(labels, scores.shape[1]).bool(), -float('inf'))
    best_wrong_scores, best_wrong_labels = wrong_scores.max(dim=1)
    margins = correct_scores - best_wrong_scores
    predictions = scores.argmax(dim=1)
    correct_mask = predictions == labels
    return {
        'margins': margins,
        'correct_scores': correct_scores,
        'best_wrong_scores': best_wrong_scores,
        'best_wrong_labels': best_wrong_labels,
        'predictions': predictions,
        'correct_mask': correct_mask,
        'error_mask': ~correct_mask,
    }


def _masked_mean(values, mask):
    if mask.any():
        return float(values[mask].mean().item())
    return 0.0


def _masked_rate(mask, condition):
    if mask.any():
        return float(condition[mask].float().mean().item())
    return 0.0


def _safe_pearson_corr(x, y, mask=None):
    if mask is not None:
        if not mask.any():
            return 0.0
        x = x[mask]
        y = y[mask]
    if x.numel() <= 1:
        return 0.0
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denom = torch.sqrt((x_centered * x_centered).sum() * (y_centered * y_centered).sum())
    if float(denom.item()) == 0.0:
        return 0.0
    return float(((x_centered * y_centered).sum() / denom).item())


def _make_confusion_pair_rows(source, representation, scores, labels, class_names, text_features=None, max_pairs=10):
    details = _score_decomposition(scores, labels)
    predictions = details['predictions']
    error_indices = torch.nonzero(details['error_mask'], as_tuple=False).flatten()
    if error_indices.numel() == 0:
        return []

    pair_stats = {}
    labels_cpu = labels.detach().cpu()
    predictions_cpu = predictions.detach().cpu()
    margins_cpu = details['margins'].detach().cpu()
    correct_cpu = details['correct_scores'].detach().cpu()
    best_wrong_cpu = details['best_wrong_scores'].detach().cpu()
    for index in error_indices.detach().cpu().tolist():
        true_idx = int(labels_cpu[index].item())
        pred_idx = int(predictions_cpu[index].item())
        key = (true_idx, pred_idx)
        entry = pair_stats.setdefault(key, {
            'count': 0,
            'margins': [],
            'correct_scores': [],
            'pred_scores': [],
        })
        entry['count'] += 1
        entry['margins'].append(float(margins_cpu[index].item()))
        entry['correct_scores'].append(float(correct_cpu[index].item()))
        entry['pred_scores'].append(float(best_wrong_cpu[index].item()))

    rows = []
    sorted_pairs = sorted(pair_stats.items(), key=lambda item: (-item[1]['count'], item[0][0], item[0][1]))
    for rank, ((true_idx, pred_idx), entry) in enumerate(sorted_pairs[:max_pairs], start=1):
        class_text_similarity = 0.0
        if text_features is not None:
            class_text_similarity = float((text_features[true_idx] * text_features[pred_idx]).sum().item())
        rows.append({
            'decision_source': source,
            'representation': representation,
            'rank': rank,
            'true_label': true_idx,
            'pred_label': pred_idx,
            'true_class': class_names[true_idx] if class_names else str(true_idx),
            'pred_class': class_names[pred_idx] if class_names else str(pred_idx),
            'count': entry['count'],
            'mean_margin': round(float(np.mean(entry['margins'])), 6),
            'mean_correct_score': round(float(np.mean(entry['correct_scores'])), 6),
            'mean_pred_score': round(float(np.mean(entry['pred_scores'])), 6),
            'class_text_similarity': round(class_text_similarity, 6),
        })
    return rows


def _compute_semantic_contamination_stats(prototypes, query_features, text_features, query_labels):
    query_labels = query_labels.to(query_features.device)
    proto_scores = torch.matmul(query_features, prototypes.t())
    proto_details = _score_decomposition(proto_scores, query_labels)

    text_scores = torch.matmul(query_features, text_features.t())
    text_details = _score_decomposition(text_scores, query_labels)
    query_correct_text_scores = text_scores[
        torch.arange(text_scores.shape[0], device=text_scores.device),
        query_labels,
    ]
    query_hard_text_scores = text_scores[
        torch.arange(text_scores.shape[0], device=text_scores.device),
        proto_details['best_wrong_labels'],
    ]
    query_pred_text_scores = text_scores[
        torch.arange(text_scores.shape[0], device=text_scores.device),
        proto_details['predictions'],
    ]

    prototype_text_scores = torch.matmul(prototypes, text_features.t())
    prototype_correct_text_scores = prototype_text_scores[query_labels, query_labels]
    prototype_hard_text_scores = prototype_text_scores[
        query_labels,
        proto_details['best_wrong_labels'],
    ]
    prototype_pred_text_scores = prototype_text_scores[
        query_labels,
        proto_details['predictions'],
    ]

    query_hard_text_gap = query_hard_text_scores - query_correct_text_scores
    query_pred_text_gap = query_pred_text_scores - query_correct_text_scores
    prototype_hard_text_gap = prototype_hard_text_scores - prototype_correct_text_scores
    prototype_pred_text_gap = prototype_pred_text_scores - prototype_correct_text_scores

    error_mask = proto_details['error_mask']
    positive_query_hard_gap = query_hard_text_gap > 0
    positive_query_pred_gap = query_pred_text_gap > 0
    positive_proto_hard_gap = prototype_hard_text_gap > 0
    positive_proto_pred_gap = prototype_pred_text_gap > 0
    text_proto_same_prediction = text_details['predictions'] == proto_details['predictions']

    return {
        'proto_hard_query_correct_text_mean': float(query_correct_text_scores.mean().item()),
        'proto_hard_query_wrong_text_mean': float(query_hard_text_scores.mean().item()),
        'proto_hard_query_wrong_minus_correct_text_mean': float(query_hard_text_gap.mean().item()),
        'proto_hard_query_wrong_text_win_rate': float(positive_query_hard_gap.float().mean().item()),
        'proto_error_query_correct_text_mean': _masked_mean(query_correct_text_scores, error_mask),
        'proto_error_query_pred_text_mean': _masked_mean(query_pred_text_scores, error_mask),
        'proto_error_query_pred_minus_correct_text_mean': _masked_mean(query_pred_text_gap, error_mask),
        'proto_error_query_pred_text_win_rate': _masked_rate(error_mask, positive_query_pred_gap),
        'proto_hard_true_proto_correct_text_mean': float(prototype_correct_text_scores.mean().item()),
        'proto_hard_true_proto_wrong_text_mean': float(prototype_hard_text_scores.mean().item()),
        'proto_hard_true_proto_wrong_minus_correct_text_mean': float(prototype_hard_text_gap.mean().item()),
        'proto_hard_true_proto_wrong_text_win_rate': float(positive_proto_hard_gap.float().mean().item()),
        'proto_error_true_proto_correct_text_mean': _masked_mean(prototype_correct_text_scores, error_mask),
        'proto_error_true_proto_pred_text_mean': _masked_mean(prototype_pred_text_scores, error_mask),
        'proto_error_true_proto_pred_minus_correct_text_mean': _masked_mean(prototype_pred_text_gap, error_mask),
        'proto_error_true_proto_pred_text_win_rate': _masked_rate(error_mask, positive_proto_pred_gap),
        'proto_margin_vs_query_hard_text_gap_corr': _safe_pearson_corr(
            proto_details['margins'],
            query_hard_text_gap,
        ),
        'proto_margin_vs_query_pred_text_gap_error_corr': _safe_pearson_corr(
            proto_details['margins'],
            query_pred_text_gap,
            error_mask,
        ),
        'text_proto_same_prediction_rate': float(text_proto_same_prediction.float().mean().item()),
        'proto_error_text_proto_same_prediction_rate': _masked_rate(error_mask, text_proto_same_prediction),
        'proto_error_text_classifier_also_wrong_rate': _masked_rate(error_mask, text_details['error_mask']),
    }


def _compute_leave_one_out_shift(features, n_way, n_support):
    if n_support <= 1:
        return {
            'leave_one_out_shift_mean': 0.0,
            'leave_one_out_shift_max': 0.0,
        }

    shift_values = []
    for class_idx in range(n_way):
        start = class_idx * n_support
        end = start + n_support
        class_features = features[start:end]
        proto_all = F.normalize(class_features.mean(dim=0, keepdim=True), dim=-1)
        for leave_idx in range(n_support):
            keep_mask = torch.ones(n_support, device=class_features.device, dtype=torch.bool)
            keep_mask[leave_idx] = False
            proto_loo = F.normalize(class_features[keep_mask].mean(dim=0, keepdim=True), dim=-1)
            shift = 1.0 - float((proto_all * proto_loo).sum(dim=-1).item())
            shift_values.append(shift)

    return {
        'leave_one_out_shift_mean': float(np.mean(shift_values)) if shift_values else 0.0,
        'leave_one_out_shift_max': float(np.max(shift_values)) if shift_values else 0.0,
    }


def _compute_support_resampling_variance(features, query_features, query_labels, n_way, n_support, num_trials):
    num_trials = max(int(num_trials), 2)
    num_query = int(query_features.shape[0])
    device = features.device
    query_labels = torch.as_tensor(query_labels, device=device, dtype=torch.long)

    trial_predictions = []
    trial_correct_scores = []
    trial_margins = []
    trial_accuracies = []

    class_offsets = torch.arange(n_way, device=device, dtype=torch.long) * n_support
    for _ in range(num_trials):
        sampled_indices = torch.randint(0, n_support, (n_way, n_support), device=device)
        sampled_indices = sampled_indices + class_offsets.unsqueeze(1)
        sampled_features = features[sampled_indices.reshape(-1)].view(n_way, n_support, -1)
        prototypes = F.normalize(sampled_features.mean(dim=1), dim=-1)
        scores = torch.matmul(query_features, prototypes.t())
        predictions = scores.argmax(dim=1)

        topk_scores = torch.topk(scores, k=min(2, n_way), dim=1).values
        if topk_scores.shape[1] == 1:
            margins = topk_scores[:, 0]
        else:
            margins = topk_scores[:, 0] - topk_scores[:, 1]

        trial_predictions.append(predictions)
        trial_correct_scores.append(scores[torch.arange(num_query, device=device), query_labels])
        trial_margins.append(margins)
        trial_accuracies.append(float((predictions == query_labels).float().mean().item()))

    prediction_tensor = torch.stack(trial_predictions, dim=0)
    correct_score_tensor = torch.stack(trial_correct_scores, dim=0)
    margin_tensor = torch.stack(trial_margins, dim=0)

    flip_rates = []
    for query_idx in range(num_query):
        counts = torch.bincount(prediction_tensor[:, query_idx], minlength=n_way)
        flip_rates.append(1.0 - float(counts.max().item()) / float(num_trials))

    return {
        'resample_prediction_flip_rate': float(np.mean(flip_rates)) if flip_rates else 0.0,
        'resample_correct_class_score_std': float(correct_score_tensor.std(dim=0, unbiased=False).mean().item()),
        'resample_margin_std': float(margin_tensor.std(dim=0, unbiased=False).mean().item()),
        'resample_accuracy_std': float(np.std(trial_accuracies)),
    }


def _compute_alignment_and_margin(features, query_features, text_features, query_labels, n_way, n_support):
    device = features.device
    query_labels = torch.as_tensor(query_labels, device=device, dtype=torch.long)
    class_labels = torch.arange(n_way, device=device, dtype=torch.long)
    prototypes = _build_class_prototypes(features, n_way, n_support)

    prototype_text_scores = torch.matmul(prototypes, text_features.t())
    prototype_text_margins, prototype_correct_text_scores = _correct_minus_best_wrong(
        prototype_text_scores,
        class_labels,
    )

    query_text_scores = torch.matmul(query_features, text_features.t())
    query_text = _score_decomposition(query_text_scores, query_labels)

    query_proto_scores = torch.matmul(query_features, prototypes.t())
    query_proto = _score_decomposition(query_proto_scores, query_labels)

    return {
        'prototype_correct_text_similarity': float(prototype_correct_text_scores.mean().item()),
        'prototype_text_margin': float(prototype_text_margins.mean().item()),
        'query_correct_text_similarity': float(query_text['correct_scores'].mean().item()),
        'query_best_wrong_text_similarity': float(query_text['best_wrong_scores'].mean().item()),
        'query_text_margin': float(query_text['margins'].mean().item()),
        'query_text_margin_std': float(query_text['margins'].std(unbiased=False).item()),
        'query_text_correct_score_correct_mean': _masked_mean(query_text['correct_scores'], query_text['correct_mask']),
        'query_text_best_wrong_score_correct_mean': _masked_mean(query_text['best_wrong_scores'], query_text['correct_mask']),
        'query_text_margin_correct_mean': _masked_mean(query_text['margins'], query_text['correct_mask']),
        'query_text_correct_score_error_mean': _masked_mean(query_text['correct_scores'], query_text['error_mask']),
        'query_text_best_wrong_score_error_mean': _masked_mean(query_text['best_wrong_scores'], query_text['error_mask']),
        'query_text_margin_error_mean': _masked_mean(query_text['margins'], query_text['error_mask']),
        'text_classifier_acc': float(query_text['correct_mask'].float().mean().item() * 100.0),
        'query_correct_prototype_similarity': float(query_proto['correct_scores'].mean().item()),
        'query_best_wrong_prototype_similarity': float(query_proto['best_wrong_scores'].mean().item()),
        'query_prototype_margin_mean': float(query_proto['margins'].mean().item()),
        'query_prototype_margin_std': float(query_proto['margins'].std(unbiased=False).item()),
        'query_prototype_correct_score_correct_mean': _masked_mean(query_proto['correct_scores'], query_proto['correct_mask']),
        'query_prototype_best_wrong_score_correct_mean': _masked_mean(query_proto['best_wrong_scores'], query_proto['correct_mask']),
        'query_prototype_margin_correct_mean': _masked_mean(query_proto['margins'], query_proto['correct_mask']),
        'query_prototype_correct_score_error_mean': _masked_mean(query_proto['correct_scores'], query_proto['error_mask']),
        'query_prototype_best_wrong_score_error_mean': _masked_mean(query_proto['best_wrong_scores'], query_proto['error_mask']),
        'query_prototype_margin_error_mean': _masked_mean(query_proto['margins'], query_proto['error_mask']),
        'prototype_classifier_acc': float(query_proto['correct_mask'].float().mean().item() * 100.0),
    }


def _compute_proto_stability_stats(feature_dict, query_feature_dict, text_features, query_labels, n_way, n_support, num_trials, class_names=None):
    stats = {}
    confusion_rows = []
    query_labels_tensor = torch.as_tensor(query_labels, device=text_features.device, dtype=torch.long)
    for name, features in feature_dict.items():
        values = {}
        values.update(_compute_intra_inter_proto_stats({name: features}, n_way, n_support)[name])
        values.update(_compute_leave_one_out_shift(features, n_way, n_support))
        values.update(
            _compute_support_resampling_variance(
                features,
                query_feature_dict[name],
                query_labels,
                n_way,
                n_support,
                num_trials,
            )
        )
        values.update(
            _compute_alignment_and_margin(
                features,
                query_feature_dict[name],
                text_features,
                query_labels,
                n_way,
                n_support,
            )
        )
        prototypes = _build_class_prototypes(features, n_way, n_support)
        query_features = query_feature_dict[name]
        values.update(
            _compute_semantic_contamination_stats(
                prototypes,
                query_features,
                text_features,
                query_labels_tensor,
            )
        )
        proto_scores = torch.matmul(query_features, prototypes.t())
        text_scores = torch.matmul(query_features, text_features.t())
        confusion_rows.extend(_make_confusion_pair_rows('prototype', name, proto_scores, query_labels_tensor, class_names, text_features))
        confusion_rows.extend(_make_confusion_pair_rows('text', name, text_scores, query_labels_tensor, class_names, text_features))
        stats[name] = values
    return stats, confusion_rows


def compute_sq_margin_gap(model, support_images, query_images, text_features,
                          n_way, n_support, n_query, params):
    """Compute support vs query margin gap diagnostic.

    Returns dict with per-episode support/query margin stats and gap.
    Uses existing _extract_visual_features for feature extraction.
    """
    with torch.no_grad():
        sup_cls, _, _ = _extract_visual_features(model, support_images, params)
        qry_cls, _, _ = _extract_visual_features(model, query_images, params)

    text_norm = F.normalize(text_features.float(), dim=-1)

    support_labels = torch.arange(n_way, device=sup_cls.device).repeat_interleave(n_support)
    query_labels = torch.arange(n_way, device=qry_cls.device).repeat_interleave(n_query)

    support_scores = sup_cls @ text_norm.t()
    query_scores = qry_cls @ text_norm.t()

    sup_parts = _score_decomposition(support_scores, support_labels)
    qry_parts = _score_decomposition(query_scores, query_labels)

    def _margin_stats(parts):
        m = parts['margins'].float()
        return {
            'mean': float(m.mean().item()),
            'std': float(m.std(unbiased=False).item()),
            'median': float(m.median().item()),
            'q25': float(m.quantile(0.25).item()),
            'q75': float(m.quantile(0.75).item()),
            'violation_ratio': float((m < 0).float().mean().item()),
            'low025_ratio': float((m < 0.25).float().mean().item()),
            'low05_ratio': float((m < 0.5).float().mean().item()),
            'low10_ratio': float((m < 1.0).float().mean().item()),
            'pos_logit_mean': float(parts['correct_scores'].float().mean().item()),
            'neg_logit_mean': float(parts['best_wrong_scores'].float().mean().item()),
        }

    sup_stats = _margin_stats(sup_parts)
    qry_stats = _margin_stats(qry_parts)

    empty_stats = {k: 0.0 for k in sup_stats}
    qry_correct_mask = qry_parts['correct_mask']
    qry_error_mask = qry_parts['error_mask']
    qry_correct_stats = _margin_stats({
        'margins': qry_parts['margins'][qry_correct_mask],
        'correct_scores': qry_parts['correct_scores'][qry_correct_mask],
        'best_wrong_scores': qry_parts['best_wrong_scores'][qry_correct_mask],
    }) if qry_correct_mask.any() else empty_stats
    qry_error_stats = _margin_stats({
        'margins': qry_parts['margins'][qry_error_mask],
        'correct_scores': qry_parts['correct_scores'][qry_error_mask],
        'best_wrong_scores': qry_parts['best_wrong_scores'][qry_error_mask],
    }) if qry_error_mask.any() else empty_stats

    gap = sup_stats['mean'] - qry_stats['mean']

    return {
        'support': sup_stats,
        'query': qry_stats,
        'query_correct': qry_correct_stats,
        'query_error': qry_error_stats,
        'gap': gap,
    }

    sup_stats = _margin_stats(sup_parts)
    qry_stats = _margin_stats(qry_parts)

    qry_correct_mask = qry_parts['correct_mask']
    qry_error_mask = qry_parts['error_mask']
    qry_correct_stats = _margin_stats({
        'margins': qry_parts['margins'][qry_correct_mask],
        'correct_scores': qry_parts['correct_scores'][qry_correct_mask],
        'best_wrong_scores': qry_parts['best_wrong_scores'][qry_correct_mask],
    }) if qry_correct_mask.any() else {k: 0.0 for k in sup_stats}
    qry_error_stats = _margin_stats({
        'margins': qry_parts['margins'][qry_error_mask],
        'correct_scores': qry_parts['correct_scores'][qry_error_mask],
        'best_wrong_scores': qry_parts['best_wrong_scores'][qry_error_mask],
    }) if qry_error_mask.any() else {k: 0.0 for k in sup_stats}

    gap = sup_stats['mean'] - qry_stats['mean']

    return {
        'support': sup_stats,
        'query': qry_stats,
        'query_correct': qry_correct_stats,
        'query_error': qry_error_stats,
        'gap': gap,
    }


def pbt_evaluate(model, support_images, query_images, text_features,
                 n_way, n_support, n_query, params,
                 margin_support_prototypes=None, eval_anchor_delta=None):
    """Patch-Level Boundary Transport: inference-time, parameter-free.

    Extracts patch tokens, computes transport direction from top-1/top-2
    class pair, applies ambiguity-weighted transport to boundary patches,
    re-aggregates and re-classifies.
    """
    pg = getattr(params, 'pbt_lambda', 0.05)
    tau = getattr(params, 'pbt_tau', 0.1)
    gate_type = getattr(params, 'pbt_gate_type', 'hard')
    gate_min = getattr(params, 'pbt_gate_min', 0.0)
    gate_max = getattr(params, 'pbt_gate_max', 0.5)
    gate_tau = getattr(params, 'pbt_gate_tau', 0.1)
    amb_type = getattr(params, 'pbt_ambiguity_type', 'exp')
    use_cosine = getattr(params, 'pbt_margin_space', 'cosine') == 'cosine'
    use_mw = getattr(params, 'pbt_use_margin_weighting', False)

    logit_scale = 4 if params.n_shot == 5 else 2

    with torch.no_grad():
        _, sup_cls, sup_patches_raw = _extract_lastlayer_feature_family(
            model, support_images, params, return_tokens=True)
        _, qry_cls, qry_patches_raw = _extract_lastlayer_feature_family(
            model, query_images, params, return_tokens=True)

    text_norm = F.normalize(text_features.float(), dim=-1)

    support_proto = _build_class_prototypes(sup_cls, n_way, n_support)

    initial_logits = logit_scale * qry_cls @ text_norm.t()
    B = initial_logits.shape[0]

    top1_cls = initial_logits.argmax(dim=1)
    mask = F.one_hot(top1_cls, n_way).bool()
    neg_logits = initial_logits.masked_fill(mask, float('-inf'))
    top2_cls = neg_logits.argmax(dim=1)

    top1_logit = initial_logits.gather(1, top1_cls.unsqueeze(1)).squeeze(1)
    top2_logit = initial_logits.gather(1, top2_cls.unsqueeze(1)).squeeze(1)

    if use_cosine:
        global_margin = qry_cls * text_norm[top1_cls] - qry_cls * text_norm[top2_cls]
        global_margin = global_margin.sum(dim=-1)
    else:
        global_margin = top1_logit - top2_logit

    if gate_type == 'hard':
        gate = ((global_margin > gate_min) & (global_margin < gate_max)).float()
    else:
        gate = torch.exp(-global_margin / gate_tau)

    d12 = F.normalize(support_proto[top1_cls] - support_proto[top2_cls], dim=-1)

    qry_patches_norm = F.normalize(qry_patches_raw, dim=-1)
    proto_top1 = support_proto[top1_cls]
    proto_top2 = support_proto[top2_cls]
    patch_sim_top1 = (qry_patches_norm * proto_top1.unsqueeze(1)).sum(dim=-1)
    patch_sim_top2 = (qry_patches_norm * proto_top2.unsqueeze(1)).sum(dim=-1)
    patch_margin = patch_sim_top1 - patch_sim_top2

    if amb_type == 'exp':
        amb_weight = torch.exp(-patch_margin.abs() / tau)
    else:
        delta_sigmoid = 0.25
        amb_weight = torch.sigmoid((delta_sigmoid - patch_margin.abs()) / tau)

    transport = pg * gate.unsqueeze(1).unsqueeze(1) * amb_weight.unsqueeze(-1) * d12.unsqueeze(1)
    transported_patches = F.normalize(qry_patches_raw + transport, dim=-1)

    if use_mw:
        cls_sim = (qry_patches_norm * qry_cls.unsqueeze(1)).sum(dim=-1)
        patch_count = int(qry_patches_norm.shape[1])
        actual_k = min(4, patch_count)
        topk_idx = cls_sim.topk(actual_k, dim=1).indices
        gather_idx = topk_idx.unsqueeze(-1).expand(-1, -1, transported_patches.shape[-1])
        selected = torch.gather(transported_patches, 1, gather_idx)
        transported_image = selected.mean(dim=1)
    else:
        transported_image = transported_patches.mean(dim=1)

    transported_image = F.normalize(transported_image, dim=-1)
    final_logits = logit_scale * transported_image @ text_norm.t()

    update_norm = (transported_image - qry_cls).norm(dim=-1)
    pred_before = initial_logits.argmax(dim=1)
    pred_after = final_logits.argmax(dim=1)
    gate_ratio = float(gate.mean().item())
    amb_mean = float(amb_weight.mean().item())
    transport_norm_mean = float(transport.norm(dim=-1).mean().item())

    diag = {
        'gate_ratio': gate_ratio,
        'amb_weight_mean': amb_mean,
        'transport_norm_mean': float(transport_norm_mean),
        'feature_update_norm_mean': float(update_norm.mean().item()),
        'pred_changed_rate': float((pred_before != pred_after).float().mean().item()),
        'top1_to_top2_margin_before': float(global_margin.mean().item()),
    }

    return final_logits, initial_logits, diag


def rg_pbt_evaluate(model, support_images, query_images, text_features,
                    n_way, n_support, n_query, params,
                    margin_support_prototypes=None, eval_anchor_delta=None):
    """Reliability-Guided Bidirectional PBT.

    Improvements over base PBT:
    1. Tighter gate (gate_max default 0.1)
    2. Reliability score to decide top-1 vs top-2 direction
    3. Bidirectional transport
    """
    pg = getattr(params, 'rg_pbt_lambda', 0.01)
    tau = getattr(params, 'rg_pbt_tau', 0.1)
    gate_max = getattr(params, 'rg_pbt_gate_max', 0.1)
    rel_alpha = getattr(params, 'rg_pbt_reliability_alpha', 0.5)
    rel_rho = getattr(params, 'rg_pbt_reliability_threshold', 0.02)
    allow_top2 = getattr(params, 'rg_pbt_allow_top2_direction', True)

    logit_scale = 4 if params.n_shot == 5 else 2

    with torch.no_grad():
        _, sup_cls, sup_patches_raw = _extract_lastlayer_feature_family(
            model, support_images, params, return_tokens=True)
        _, qry_cls, qry_patches_raw = _extract_lastlayer_feature_family(
            model, query_images, params, return_tokens=True)

    text_norm = F.normalize(text_features.float(), dim=-1)
    support_proto = _build_class_prototypes(sup_cls, n_way, n_support)

    initial_logits = logit_scale * qry_cls @ text_norm.t()
    B = initial_logits.shape[0]

    top1_cls = initial_logits.argmax(dim=1)
    mask = F.one_hot(top1_cls, n_way).bool()
    neg_logits = initial_logits.masked_fill(mask, float('-inf'))
    top2_cls = neg_logits.argmax(dim=1)

    global_margin_cos = (qry_cls * text_norm[top1_cls]).sum(dim=-1) - \
                        (qry_cls * text_norm[top2_cls]).sum(dim=-1)

    gate = ((global_margin_cos > 0) & (global_margin_cos < gate_max)).float()

    proto_top1 = support_proto[top1_cls]
    proto_top2 = support_proto[top2_cls]

    R_global_top1 = (qry_cls * proto_top1).sum(dim=-1)
    R_global_top2 = (qry_cls * proto_top2).sum(dim=-1)

    qry_patches_norm = F.normalize(qry_patches_raw, dim=-1)
    R_patch_top1 = (qry_patches_norm * proto_top1.unsqueeze(1)).sum(dim=-1).mean(dim=-1)
    R_patch_top2 = (qry_patches_norm * proto_top2.unsqueeze(1)).sum(dim=-1).mean(dim=-1)

    R1 = rel_alpha * R_global_top1 + (1 - rel_alpha) * R_patch_top1
    R2 = rel_alpha * R_global_top2 + (1 - rel_alpha) * R_patch_top2

    rel_diff = R1 - R2
    use_top1_dir = (rel_diff > rel_rho)
    use_top2_dir = allow_top2 & (rel_diff < -rel_rho)
    use_transport = gate > 0

    top1_dir_mask = use_transport & use_top1_dir
    top2_dir_mask = use_transport & use_top2_dir
    no_transport_mask = ~use_transport

    d_top1 = F.normalize(proto_top1 - proto_top2, dim=-1)
    d_top2 = F.normalize(proto_top2 - proto_top1, dim=-1)

    direction = torch.zeros_like(d_top1)
    direction[top1_dir_mask] = d_top1[top1_dir_mask]
    direction[top2_dir_mask] = d_top2[top2_dir_mask]

    patch_margin = (qry_patches_norm * proto_top1.unsqueeze(1)).sum(dim=-1) - \
                   (qry_patches_norm * proto_top2.unsqueeze(1)).sum(dim=-1)
    amb_weight = torch.exp(-patch_margin.abs() / tau)

    active_mask = (top1_dir_mask | top2_dir_mask).float()
    transport = pg * active_mask.unsqueeze(1).unsqueeze(1) * amb_weight.unsqueeze(-1) * direction.unsqueeze(1)
    transported_patches = F.normalize(qry_patches_raw + transport, dim=-1)
    transported_image = F.normalize(transported_patches.mean(dim=1), dim=-1)
    final_logits = logit_scale * transported_image @ text_norm.t()

    pred_before = initial_logits.argmax(dim=1)
    pred_after = final_logits.argmax(dim=1)

    gate_ratio = float(gate.mean().item())
    top1_dir_ratio = float(top1_dir_mask.float().mean().item())
    top2_dir_ratio = float(top2_dir_mask.float().mean().item())
    transport_ratio = float(active_mask.mean().item())
    amb_mean = float(amb_weight.mean().item())
    update_norm = (transported_image - qry_cls).norm(dim=-1)
    transport_norm = transport.norm(dim=-1).mean(dim=-1)

    diag = {
        'gate_ratio': gate_ratio,
        'top1_dir_ratio': top1_dir_ratio,
        'top2_dir_ratio': top2_dir_ratio,
        'transport_ratio': transport_ratio,
        'amb_weight_mean': amb_mean,
        'transport_norm_mean': float(transport[active_mask.bool()].norm(dim=-1).mean().item()) if active_mask.any() else 0.0,
        'feature_update_norm_mean': float(update_norm.mean().item()),
        'pred_changed_rate': float((pred_before != pred_after).float().mean().item()),
        'R1_mean': float(R1.mean().item()),
        'R2_mean': float(R2.mean().item()),
        'rel_diff_mean': float(rel_diff.mean().item()),
    }

    return final_logits, initial_logits, diag


>>>>>>> Stashed changes
def finetune(args, dataset):
    current_time = datetime.now()

    time_str = current_time.strftime("%Y-%m-%d %H:%M:%S")
    out_file = 'output/log/'+dataset + '/coop_lora/'
    if os.path.exists(out_file):
        out_file = out_file + time_str+'.txt'
        out = open(out_file, 'a')
    else:
        os.makedirs('output/log/'+dataset + '/coop_lora')
        out_file = out_file + time_str+'.txt'
        out = open(out_file, 'a')

    
    n_way = args.test_n_way
    n_support = args.n_shot
    n_query = 15

    total_num = 0
    iter_num = 800 if args.n_shot == 1 else 400
    acc_all = []
<<<<<<< Updated upstream
=======
    cls_acc_all = []
    patch_acc_all = []
    cls_patch_acc_all = []
    analysis_rows = []
    layerwise_cls_acc_all = []
    layerwise_patch_acc_all = []
    layerwise_topk_acc_all = {}
    layerwise_rows = []
    proto_rows = []
    confusion_rows = []
    patch_text_overlap_rows = []
    patch_learning_dynamics_rows = []
    semantic_drift_rows = []
    token_attribution_rows = []
    token_pair_attribution_rows = []
    proto_stats_all = {}
    rw_cpac_rows = []
    rw_cpac_pair_rows = []
    margin_rows = []
>>>>>>> Stashed changes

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
        '''
        label_names=["Apple (Apple scab)",
                    "Apple (Black rot)",
                    "Apple (Cedar apple rust)",
                    "Apple (healthy)",
                    "Blueberry (healthy)",
                    "Cherry (including sour) (Powdery mildew)",
                    "Cherry (including sour) (healthy)",
                    "Corn (maize) (Cercospora leaf spot Gray leaf spot)",
                    "Corn (maize) (Common rust)",
                    "Corn (maize) (Northern Leaf Blight)",
                    "Corn (maize) (healthy)",
                    "Grape (Black rot)",
                    "Grape (Esca, Black_Measles)",
                    "Grape (Leaf blight, Isariopsis Leaf Spot)",
                    "Grape (healthy)",
                    "Orange (Haunglongbing, Citrus greening)",
                    "Peach (Bacterial spot)",
                    "Peach (healthy)",
                    "Pepper, bell (Bacterial spot)",
                    "Pepper, bell (healthy)",
                    "Potato (Early blight)",
                    "Potato (Late blight)",
                    "Potato (healthy)",
                    "Raspberry (healthy)",
                    "Soybean (healthy)",
                    "Squash (Powdery mildew)",
                    "Strawberry (Leaf scorch)",
                    "Strawberry (healthy)",
                    "Tomato (Bacterial spot)",
                    "Tomato (Early blight)",
                    "Tomato (Late blight)",
                    "Tomato (Leaf Mold)",
                    "Tomato (Septoria leaf spot)",
                    "Tomato (Spider mites Two-spotted spider mite",
                    "Tomato (Target Spot)",
                    "Tomato (Tomato Yellow Leaf Curl Virus)",
                    "Tomato (Tomato mosaic virus)",
                    "Tomato (healthy)"]
    '''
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

    for i, (x, y) in enumerate(data_loader):
        ### no aug: x: [cps, spc + qpc, 3, 224, 224]; y: [cps, spc + qpc]
        ### aug: x: list of [cps, spc + qpc, 3, 224, 224], list len = 5; y: list of [cps, spc + qpc], list len = 5
        ### aug list: first element refers to no aug, each row in y is the same
        
        if params.aug:
            idxs = [row[0].item() for row in y[0]]
        else:
            idxs = [row[0].item() for row in y]
        batch_classnames = [label_names[idx] for idx in idxs]
        
        clip_model = load_clip_to_cpu(args)
        list_lora_layers = apply_lora(args, clip_model)
        coop_lora_model = CustomCLIP(args, batch_classnames, clip_model, params)
        
        #### load source-domain-trained model ####
        if params.ckp_path is not None:
            pre_model_state_dict = torch.load(params.ckp_path)
            model_state_dict = coop_lora_model.state_dict()
            number = 0
            for name in pre_model_state_dict['state'].keys():
                if name in model_state_dict.keys() and "prompt_learner.token_" not in name:# and "lora" not in name:
                    number += 1
                    model_state_dict[name] = pre_model_state_dict['state'][name]
            coop_lora_model.load_state_dict(model_state_dict)
        ##########################################
        
        for name, param in coop_lora_model.named_parameters():
            # Keep in float32; autocast handles dtype conversion during forward
            pass

        for name, param in coop_lora_model.named_parameters():
            
            if "prompt_learner" not in name and "lora" not in name and "txt_w" not in name and "vpt" not in name and 'txt2visual_proj' not in name and 'ln_1_pos' not in name and 'pos_rate' not in name :
                #print('nograd:',name)
                param.requires_grad_(False)
            #else:
                #print('grad:',name)
       #exit()
        total_epoch = args.total_epoch
        batch_size = 9999 # use all support samples in each step

        lora_params = get_lora_parameters(coop_lora_model)
        coop_params=[]
        other_params=[]
        for name, param in coop_lora_model.named_parameters():
            if "prompt_learner" in name:
                coop_params.append(param)
            elif "lora" not in name:
                other_params.append(param)
                

        lora_optimizer = torch.optim.AdamW(#[
                                    #   {'params':visual_params, 'lr':2e-4},
                                    #    {'params':text_params, 'lr':0.2}
                                    #],
                                    lora_params, lr=args.lora_lr,
                                    # [{'params':lora_params, 'lr':2e-4},
                                    # {'params':coop_params,'lr':0.002}],                                    
                                    #weight_decay=1e-2, 
                                    #betas=(0.9, 0.999), 
                                    )
        coop_optimizer = torch.optim.SGD(
            coop_params,lr=args.coop_lr,momentum=0.9,weight_decay=5e-4
        )
        other_optimizer = torch.optim.SGD(
            other_params,lr=args.base_lr,momentum=0.9,weight_decay=5e-4
        )
    
        coop_lora_model = coop_lora_model.cuda()

        # ##################
        if params.aug:
            n_query = x[0].size(1) - n_support
            multi_x = x
            sup_x = []; qry_x = []; label = []
            for x in multi_x:
                x = x.cuda()
                x_var = Variable(x)

                support_size = n_way * n_support 
               
                # [0,0,0,0,0,1,1,1,1,1,2,2,2,2,2,3,3,3,3,3,4,4,4,4,4]
                y_a_i = Variable(torch.from_numpy(np.repeat(range(n_way), n_support))).cuda() 
                x_b_i = x_var[:, n_support:,:,:,:].contiguous().view(n_way* n_query, *x.size()[2:]) 
                x_a_i = x_var[:,:n_support,:,:,:].contiguous().view(n_way* n_support, *x.size()[2:]) # (25, 3, 224, 224)

                sup_x.append(x_a_i); qry_x.append(x_b_i); label.append(y_a_i)

            x_a_i = torch.cat(sup_x, dim=0) # [num_aug * cps * spc, c, h, w]
            y_a_i = torch.cat(label, dim=0) # [num_aug * cps * spc]
            #x_a_i = sup_x[1] # [cps * spc, c, h, w]
            #y_a_i = label[1] # [cps * spc]

            x_b_i = qry_x[0] # [cps * qpc, c, h, w], only use the no-aug version
           
        else:
            n_query = x.size(1) - n_support
            x = x.cuda()
            x_var = Variable(x)

            support_size = n_way * n_support 
           
            # [0,0,0,0,0,1,1,1,1,1,2,2,2,2,2,3,3,3,3,3,4,4,4,4,4]
            y_a_i = Variable(torch.from_numpy(np.repeat(range(n_way), n_support))).cuda() 
            x_b_i = x_var[:, n_support:,:,:,:].contiguous().view(n_way* n_query, *x.size()[2:]) 
            x_a_i = x_var[:,:n_support,:,:,:].contiguous().view(n_way* n_support, *x.size()[2:]) # (25, 3, 224, 224)

        support_size = x_a_i.shape[0]
<<<<<<< Updated upstream
        
=======
        pre_patch_dynamics = {}
        if params.analysis_patch_learning_dynamics or params.analysis_token_attribution:
            coop_lora_model.eval()
            with torch.no_grad():
                with autocast_context():
                    pre_text_features = _build_text_features(coop_lora_model, params)
                    pre_support_cls, _, pre_support_patches = _extract_layerwise_visual_features(
                        coop_lora_model,
                        support_eval_x.cuda(),
                        params,
                    )
                    pre_query_cls, _, pre_query_patches = _extract_layerwise_visual_features(
                        coop_lora_model,
                        x_b_i.cuda(),
                        params,
                    )
            pre_patch_dynamics = {
                'text_features': pre_text_features.detach(),
                'support': (pre_support_cls.detach(), pre_support_patches.detach()),
                'query': (pre_query_cls.detach(), pre_query_patches.detach()),
            }

        if params.analysis_semantic_drift and not pre_patch_dynamics:
            coop_lora_model.eval()
            with torch.no_grad():
                with autocast_context():
                    pre_text_features = _build_text_features(coop_lora_model, params)
                    pre_support_cls, _, pre_support_patches = _extract_layerwise_visual_features(
                        coop_lora_model,
                        support_eval_x.cuda(),
                        params,
                    )
                    pre_query_cls, _, pre_query_patches = _extract_layerwise_visual_features(
                        coop_lora_model,
                        x_b_i.cuda(),
                        params,
                    )
            pre_patch_dynamics = {
                'text_features': pre_text_features.detach(),
                'support': (pre_support_cls.detach(), pre_support_patches.detach()),
                'query': (pre_query_cls.detach(), pre_query_patches.detach()),
            }

        # === RW-CPAC: Frozen references ===
        rw_cpac_enabled = (params.rw_cpac_lambda_comp > 0 or
                           params.rw_cpac_lambda_preserve > 0 or
                           params.rw_cpac_lambda_struct > 0)
        rw_cpac_align = getattr(params, 'rw_cpac_align', False)
        rw_cpac_dc = getattr(params, 'rw_cpac_dc_mode', False)
        frozen_text_features = None
        support_prototypes = None
        anchor_delta = None
        anchor_optimizer = None
        dc_directions = None
        dc_gate_logits = None
        dc_gate_optimizer = None
        rw_cpac_diag = {}

        if rw_cpac_enabled or rw_cpac_align:
            coop_lora_model.eval()
            with torch.no_grad():
                with autocast_context():
                    frozen_text_features = _build_text_features(coop_lora_model, params).float()
                    support_prototypes = compute_support_prototypes(
                        coop_lora_model, support_eval_x.cuda(), n_way, n_support, params
                    )
            if rw_cpac_dc:
                # DC-CPAC: direction-constrained mode
                dc_directions, dc_proj_sim = compute_dc_directions(
                    frozen_text_features, support_prototypes
                )
                dc_gate_logits = torch.nn.Parameter(torch.zeros(n_way, device='cuda'))
                dc_gate_optimizer = torch.optim.AdamW(
                    [dc_gate_logits], lr=params.rw_cpac_anchor_lr)
            else:
                # Free residual mode
                anchor_delta = torch.nn.Parameter(torch.zeros(
                    n_way, frozen_text_features.shape[1], device='cuda'))
                anchor_optimizer = torch.optim.AdamW(
                    [anchor_delta], lr=params.rw_cpac_anchor_lr)
            coop_lora_model.train()

        # Pre-compute TCE text features (after model setup, before training)
        tce_alpha = getattr(params, 'tce_alpha', 0.0)
        tce_enabled = tce_alpha > 0
        tce_text_features_cache = None
        if tce_enabled:
            coop_lora_model.eval()
            with torch.no_grad():
                # Build text features without autocast to avoid dtype issues
                prompts = coop_lora_model.prompt_learner()
                tokenized_prompts = coop_lora_model.tokenized_prompts
                with autocast_context():
                    text_feat = coop_lora_model.text_encoder(prompts, tokenized_prompts, params=params)
                tce_text_features_cache = F.normalize(text_feat.float(), dim=-1).detach()
            coop_lora_model.train()

        # === Oracle Covariance Margin: pre-compute stats from initial model ===
        oracle_stats = None
        oracle_margins_cache = None
        oracle_sup_proto = None
        oracle_qry_patches = None
        oracle_top1_cls = None
        oracle_top2_cls = None
        if getattr(params, 'oracle_boundary_reweight', False) or \
           getattr(params, 'oracle_boundary_contrastive', False) or \
           getattr(params, 'oracle_infer_weight', False):
            try:
                from oracle_cov_margin import compute_oracle_stats, compute_patch_margins
                with torch.no_grad():
                    with autocast_context():
                        params.aux_container['return_visual_tokens'] = True
                        sup_out = coop_lora_model.image_encoder(support_eval_x.cuda(), params)
                        qry_out = coop_lora_model.image_encoder(x_b_i.cuda(), params)
                        params.aux_container.pop('return_visual_tokens', None)
                        eval_text = _build_text_features(coop_lora_model, params)

                # Bug fix: image_encoder returns {'cls','patches'} dict when return_visual_tokens=True.
                # The aux_container['visual_tokens'] key was never written by the model.
                sup_patches_feat = sup_out['patches'] if isinstance(sup_out, dict) else None
                qry_patches_feat = qry_out['patches'] if isinstance(qry_out, dict) else None

                if sup_patches_feat is not None and qry_patches_feat is not None:
                    all_patches = torch.cat([sup_patches_feat.float(), qry_patches_feat.float()], dim=0)
                    all_labels = torch.cat([y_a_i.cuda(), torch.arange(n_way).repeat_interleave(n_query).cuda()])
                    oracle_stats = compute_oracle_stats(
                        all_patches, all_labels, n_way, n_support + n_query,
                        shrinkage_lambda=getattr(params, 'oracle_shrinkage_lambda', 0.5),
                        epsilon=getattr(params, 'oracle_epsilon', 1e-4))
                    oracle_sup_proto = _build_class_prototypes(sup_patches_feat.mean(dim=1).float(), n_way, n_support)
                    qry_cls_feat = qry_patches_feat.float().mean(dim=1)
                    text_norm = F.normalize(eval_text.float(), dim=-1)
                    init_logits = 4 * F.normalize(qry_cls_feat, dim=-1) @ text_norm.t() if n_support == 5 else 2 * F.normalize(qry_cls_feat, dim=-1) @ text_norm.t()
                    oracle_top1_cls = init_logits.argmax(dim=1)
                    oracle_top2_cls = init_logits.masked_fill(F.one_hot(oracle_top1_cls, n_way).bool(), float('-inf')).argmax(dim=1)
                    oracle_qry_patches = qry_patches_feat.float()
            except Exception as e:
                print(f'[Oracle] setup failed: {e}')

>>>>>>> Stashed changes
        epoch_loss = []
        pair_loss_history = []
        pair_margin_history = []
        rw_cpac_comp_losses = []
        rw_cpac_preserve_losses = []
        rw_cpac_struct_losses = []

        coop_lora_model.train()
        for epoch in range(total_epoch):
            rand_id = np.random.permutation(support_size)
            
            for j in range(0, support_size, batch_size):
                coop_optimizer.zero_grad()
                lora_optimizer.zero_grad()
                other_optimizer.zero_grad()
                if anchor_optimizer is not None:
                    anchor_optimizer.zero_grad()
                if dc_gate_optimizer is not None:
                    dc_gate_optimizer.zero_grad()

                selected_id = torch.from_numpy(rand_id[j: min(j+batch_size, support_size)]).cuda()

                z_batch = x_a_i[selected_id]
                y_batch = y_a_i[selected_id]  # support label
                params.aux_container['label'] = y_batch

                # Compute DC-CPAC anchor if in DC mode
                current_anchor_delta = None
                if rw_cpac_dc and dc_gate_logits is not None:
                    # DC anchors are differentiable through gate_logits
                    # Pre-compute delta from frozen text features (constant)
                    dc_anchors, dc_alphas = apply_dc_anchor(
                        frozen_text_features, dc_directions,
                        dc_gate_logits, params.rw_cpac_alpha_max)
                    current_anchor_delta = dc_anchors - frozen_text_features
                elif rw_cpac_enabled and anchor_delta is not None:
                    current_anchor_delta = anchor_delta

                # Set TCE parameters for support forward pass
                if tce_enabled and tce_text_features_cache is not None:
                    params.aux_container['tce_layers'] = getattr(params, 'tce_layers', [8, 10])
                    params.aux_container['tce_alpha'] = tce_alpha
                    params.aux_container['tce_mode'] = getattr(params, 'tce_mode', 'contrast')
                    params.aux_container['tce_text_features'] = tce_text_features_cache
                    params.aux_container['tce_labels'] = y_batch

                logits = coop_lora_model(z_batch, params=params,
                                         anchor_delta=current_anchor_delta if (rw_cpac_enabled or rw_cpac_align or rw_cpac_dc) else None)

                # Clear TCE parameters
                if tce_enabled:
                    params.aux_container.pop('tce_layers', None)
                    params.aux_container.pop('tce_alpha', None)
                    params.aux_container.pop('tce_mode', None)
                    params.aux_container.pop('tce_text_features', None)
                    params.aux_container.pop('tce_labels', None)
                loss = F.cross_entropy(logits, y_batch)
<<<<<<< Updated upstream
=======

                # === Oracle: sample-level boundary reweighting ===
                if getattr(params, 'oracle_boundary_reweight', False) and oracle_stats is not None:
                    try:
                        from oracle_cov_margin import compute_patch_margins
                        with torch.no_grad():
                            params.aux_container['return_visual_tokens'] = True
                            _vout = coop_lora_model.image_encoder(z_batch, params)
                            _tp = _vout['patches'] if isinstance(_vout, dict) else params.aux_container.get('visual_tokens', None)
                            params.aux_container.pop('return_visual_tokens', None)
                        if _tp is not None:
                            _tf = _build_text_features(coop_lora_model, params)
                            _tn = F.normalize(_tf.float(), dim=-1)
                            _ps = F.normalize(_tp.float(), dim=-1)
                            _sim = torch.matmul(_ps, _tn.t())
                            _p1 = _sim.argmax(dim=-1)
                            _p1s = _sim.gather(2, _p1.unsqueeze(-1)).squeeze(-1)
                            _cs = _sim.gather(2, y_batch.unsqueeze(-1).unsqueeze(-1).expand(-1, _tp.shape[1], 1)).squeeze(-1)
                            _tm = _p1s - _cs
                            _risk = (_tm < getattr(params, 'oracle_boundary_delta', 0.0)).float().mean(dim=1)
                            _sw = 1.0 + getattr(params, 'oracle_boundary_alpha', 0.5) * _risk
                            loss = (_sw * F.cross_entropy(logits, y_batch, reduction='none')).mean()
                    except Exception:
                        pass

                # === Oracle: boundary-patch contrastive loss ===
                if getattr(params, 'oracle_boundary_contrastive', False) and oracle_stats is not None:
                    try:
                        with torch.no_grad():
                            params.aux_container['return_visual_tokens'] = True
                            _vout2 = coop_lora_model.image_encoder(z_batch, params)
                            _tp2 = _vout2['patches'] if isinstance(_vout2, dict) else params.aux_container.get('visual_tokens', None)
                            params.aux_container.pop('return_visual_tokens', None)
                        if _tp2 is not None:
                            _tf2 = _build_text_features(coop_lora_model, params)
                            _tn2 = F.normalize(_tf2.float(), dim=-1)
                            _ps2 = F.normalize(_tp2.float(), dim=-1)
                            _sim2 = torch.matmul(_ps2, _tn2.t())
                            _p1_2 = _sim2.argmax(dim=-1)
                            _p1s2 = _sim2.gather(2, _p1_2.unsqueeze(-1)).squeeze(-1)
                            _cs2 = _sim2.gather(2, y_batch.unsqueeze(-1).unsqueeze(-1).expand(-1, _tp2.shape[1], 1)).squeeze(-1)
                            _tm2 = _p1s2 - _cs2
                            _dp = getattr(params, 'oracle_bc_delta_pos', 0.1)
                            _dn = getattr(params, 'oracle_bc_delta_neg', 0.1)
                            _pos_m = _tm2 > _dp
                            _neg_m = _tm2 < -_dn
                            _amb_m = ~_pos_m & ~_neg_m
                            if _pos_m.any() and _neg_m.any() and _amb_m.any():
                                _pc = _pos_m.float().sum(dim=1).clamp(min=1)
                                _by = (_tp2.float() * _pos_m.unsqueeze(-1).float()).sum(dim=1) / _pc.unsqueeze(-1)
                                _by = F.normalize(_by, dim=-1)
                                _nc = _neg_m.float().sum(dim=1).clamp(min=1)
                                _bh = (_tp2.float() * _neg_m.unsqueeze(-1).float()).sum(dim=1) / _nc.unsqueeze(-1)
                                _bh = F.normalize(_bh, dim=-1)
                                _af = _tp2.float()[_amb_m]
                                _aby = _by.unsqueeze(1).expand(-1, _tp2.shape[1], -1)[_amb_m]
                                _abh = _bh.unsqueeze(1).expand(-1, _tp2.shape[1], -1)[_amb_m]
                                _afn = F.normalize(_af, dim=-1)
                                _dp_loss = 1.0 - (_afn * _aby).sum(dim=-1)
                                _dn_loss = 1.0 - (_afn * _abh).sum(dim=-1)
                                _lbc = F.relu(getattr(params, 'oracle_bc_gamma', 0.1) + _dp_loss - _dn_loss).mean()
                                loss = loss + getattr(params, 'oracle_bc_beta', 0.1) * _lbc
                    except Exception:
                        pass

                if params.analysis_hard_neg_margin_weight > 0:
                    with torch.no_grad():
                        with autocast_context():
                            params.aux_container['return_visual_tokens'] = True
                            visual_outputs = coop_lora_model.image_encoder(z_batch, params)
                            patch_tokens = visual_outputs['patches'] if isinstance(visual_outputs, dict) else params.aux_container.get('visual_tokens', None)
                            params.aux_container.pop('return_visual_tokens', None)
                        if patch_tokens is not None:
                            patch_norm = F.normalize(patch_tokens.float(), dim=-1)
                            text_features_train = _build_text_features(coop_lora_model, params)
                            text_norm = F.normalize(text_features_train.float(), dim=-1)
                            patch_text_sim = torch.matmul(patch_norm, text_norm.t())
                            pred_text = patch_text_sim.argmax(dim=-1)
                            pred_text_score = patch_text_sim.gather(2, pred_text.unsqueeze(-1)).squeeze(-1)
                            correct_score = patch_text_sim.gather(2, y_batch.unsqueeze(-1).unsqueeze(-1).expand(-1, patch_tokens.shape[1], 1)).squeeze(-1)
                            patch_margin = pred_text_score - correct_score
                            topk_margin = patch_margin.topk(min(4, patch_tokens.shape[1]), dim=1).values
                            hard_neg_loss = torch.clamp(topk_margin - 0.05, min=0.0).mean()
                            loss = loss + params.analysis_hard_neg_margin_weight * hard_neg_loss
>>>>>>> Stashed changes
                # print(loss)

                # RW-CPAC loss
                if rw_cpac_enabled and (anchor_delta is not None or rw_cpac_dc):
                    logit_scale = 4 if params.n_shot == 5 else 2
                    current_text = params.aux_container['txt_feat'].float()
                    comp_topk = getattr(params, 'rw_cpac_comp_topk', 0)
                    comp_tau = getattr(params, 'rw_cpac_comp_tau', 0.1)
                    l_comp, l_preserve, l_struct, diag = compute_rw_cpac_losses(
                        current_text, frozen_text_features, support_prototypes,
                        logit_scale, params.rw_cpac_margin, params.rw_cpac_risk_mode,
                        topk=comp_topk, tau=comp_tau,
                    )
                    loss = (loss
                            + params.rw_cpac_lambda_comp * l_comp
                            + params.rw_cpac_lambda_preserve * l_preserve
                            + params.rw_cpac_lambda_struct * l_struct)
                    # DC-CPAC gate loss
                    if rw_cpac_dc and dc_gate_logits is not None:
                        l_gate = compute_gate_loss(dc_gate_logits)
                        loss = loss + params.rw_cpac_lambda_gate * l_gate
                    rw_cpac_comp_losses.append(l_comp.item())
                    rw_cpac_preserve_losses.append(l_preserve.item())
                    rw_cpac_struct_losses.append(l_struct.item())
                    rw_cpac_diag = diag
                elif rw_cpac_align and anchor_delta is not None:
                    l_align = compute_alignment_loss(anchor_delta, frozen_text_features, support_prototypes)
                    loss = loss + l_align

                # Pairwise hard-negative margin loss
                if getattr(params, 'pair_margin_enabled', False):
                    pg = getattr(params, 'pair_margin_gamma', 0.1)
                    pa = getattr(params, 'pair_margin_alpha', 0.1)
                    pos_logits = logits.gather(1, y_batch.unsqueeze(1)).squeeze(1)
                    one_hot_y = F.one_hot(y_batch, num_classes=logits.size(1)).bool()
                    neg_logits = logits.masked_fill(one_hot_y, float('-inf'))
                    hardest_neg_logits = neg_logits.max(dim=1).values
                    raw_margin = pos_logits - hardest_neg_logits
                    pair_loss = torch.relu(pg - raw_margin).mean()
                    loss = loss + pa * pair_loss
                    pair_loss_history.append(float(pair_loss.item()))
                    pair_margin_history.append({
                        'raw_margin_mean': float(raw_margin.mean().item()),
                        'pos_logit_mean': float(pos_logits.mean().item()),
                        'neg_logit_mean': float(hardest_neg_logits.mean().item()),
                        'margin_violation_ratio': float((raw_margin < pg).float().mean().item()),
                    })

                epoch_loss.append(loss.cpu().detach().numpy())
                loss.backward()
                #print(coop_lora_model.text_encoder.alphas.grad); exit()
                coop_optimizer.step()
                lora_optimizer.step()
                other_optimizer.step()
                if anchor_optimizer is not None:
                    anchor_optimizer.step()
                if dc_gate_optimizer is not None:
                    dc_gate_optimizer.step()

        # if args.save_lora:
        #     save_lora(args, list_lora_layers)

        if pair_loss_history:
            pm_mean = np.mean([m['raw_margin_mean'] for m in pair_margin_history])
            pm_viol = np.mean([m['margin_violation_ratio'] for m in pair_margin_history])
            pm_pos = np.mean([m['pos_logit_mean'] for m in pair_margin_history])
            pm_neg = np.mean([m['neg_logit_mean'] for m in pair_margin_history])
            log(out, 'PairMargin epoch_avg_loss=%.4f raw_margin=%.4f viol_ratio=%.4f pos=%.4f neg=%.4f' % (
                np.mean(pair_loss_history), pm_mean, pm_viol, pm_pos, pm_neg))

        coop_lora_model.eval()

        # [0,0,0,....,1,1,1,......4,4,4,...]
        y_query = np.repeat(range(n_way), n_query)
        params.aux_container['label'] = torch.tensor(y_query).cuda()

        #print(F.softplus(coop_lora_model.text_encoder.alphas) / F.softplus(coop_lora_model.text_encoder.alphas).sum()); exit()
       
<<<<<<< Updated upstream
        output = coop_lora_model(x_b_i.cuda(), params=params)#, sp_img=x_a_i.cuda())
=======
        # Compute evaluation anchor delta
        eval_anchor_delta = None
        if rw_cpac_dc and dc_gate_logits is not None:
            with torch.no_grad():
                dc_anchors_eval, _ = apply_dc_anchor(
                    frozen_text_features, dc_directions,
                    dc_gate_logits, params.rw_cpac_alpha_max)
                eval_anchor_delta = dc_anchors_eval - frozen_text_features
        elif rw_cpac_enabled and anchor_delta is not None:
            eval_anchor_delta = anchor_delta

        margin_mode = getattr(params, 'margin_mode', 'none')
        margin_support_prototypes = None
        if margin_mode != 'none':
            with torch.no_grad():
                with autocast_context():
                    margin_support_prototypes = compute_support_prototypes(
                        coop_lora_model, support_eval_x.cuda(), n_way, n_support, params
                    )

        if getattr(params, 'analysis_sq_margin_gap', False):
            with torch.no_grad():
                with autocast_context():
                    sq_text = _build_text_features(coop_lora_model, params)
                    sq_result = compute_sq_margin_gap(
                        coop_lora_model, support_eval_x.cuda(), x_b_i.cuda(),
                        sq_text, n_way, n_support, n_query, params,
                    )
                    sq_log = 'SQGap sup=%.4f qry=%.4f gap=%.4f q_corr=%.4f q_err=%.4f' % (
                        sq_result['support']['mean'], sq_result['query']['mean'],
                        sq_result['gap'],
                        sq_result['query_correct']['mean'], sq_result['query_error']['mean'])
                    log(out, sq_log)

        # Set TCE parameters for evaluation
        tce_alpha = getattr(params, 'tce_alpha', 0.0)
        tce_enabled = tce_alpha > 0
        if tce_enabled:
            with torch.no_grad():
                with autocast_context():
                    tce_text = _build_text_features(coop_lora_model, params)
            params.aux_container['tce_layers'] = getattr(params, 'tce_layers', [8, 10])
            params.aux_container['tce_alpha'] = tce_alpha
            params.aux_container['tce_mode'] = getattr(params, 'tce_mode', 'contrast')
            params.aux_container['tce_text_features'] = tce_text.detach()
            # For evaluation, we don't have labels, so TCE will use predicted class
            params.aux_container['tce_labels'] = None

        pbt_diag = {}
        pbt_initial_logits = None
        if getattr(params, 'rg_pbt_enabled', False):
            with torch.no_grad(), autocast_context():
                eval_text = _build_text_features(coop_lora_model, params)
                output, pbt_initial_logits, pbt_diag = rg_pbt_evaluate(
                    coop_lora_model, support_eval_x.cuda(), x_b_i.cuda(),
                    eval_text, n_way, n_support, n_query, params,
                    margin_support_prototypes=margin_support_prototypes,
                    eval_anchor_delta=eval_anchor_delta,
                )
            pbt_diag['method'] = 'rg_pbt'
        elif getattr(params, 'pbt_enabled', False):
            with torch.no_grad(), autocast_context():
                eval_text = _build_text_features(coop_lora_model, params)
                output, pbt_initial_logits, pbt_diag = pbt_evaluate(
                    coop_lora_model, support_eval_x.cuda(), x_b_i.cuda(),
                    eval_text, n_way, n_support, n_query, params,
                    margin_support_prototypes=margin_support_prototypes,
                    eval_anchor_delta=eval_anchor_delta,
                )
            pbt_diag['method'] = 'pbt'
        else:
            output = coop_lora_model(x_b_i.cuda(), params=params,
                                       anchor_delta=eval_anchor_delta if (rw_cpac_enabled or rw_cpac_align or rw_cpac_dc) else None,
                                       support_prototypes=margin_support_prototypes)

        # === Oracle inference-time patch reweighting ===
        if getattr(params, 'oracle_infer_weight', False) and oracle_stats is not None:
            try:
                from tir_cov_margin import compute_tir_scores, apply_tir_reweighting, patch_score_statistics
                from oracle_cov_margin import normalize_margin_per_image
                with torch.no_grad(), autocast_context():
                    params.aux_container['return_visual_tokens'] = True
                    _evout = coop_lora_model.image_encoder(x_b_i.cuda(), params)
                    # Bug fix: image_encoder returns dict {'cls','patches'} when return_visual_tokens=True.
                    _eqp = _evout['patches'] if isinstance(_evout, dict) else params.aux_container.get('visual_tokens', None)
                    params.aux_container.pop('return_visual_tokens', None)
                if _eqp is not None:
                    _eqp = _eqp.float()  # Cast to fp32 in case autocast leaked fp16.
                    _etext = _build_text_features(coop_lora_model, params)
                    _etn = F.normalize(_etext.float(), dim=-1)
                    # Force LoRA weights back to fp16 to avoid dtype mismatch in subsequent calls.
                    for _m in coop_lora_model.modules():
                        if hasattr(_m, 'weight') and _m.weight is not None and _m.weight.dtype != torch.float16:
                            if 'LinearLoRA' in type(_m).__name__ or 'MergedLinear' in type(_m).__name__ or 'PlainMultiheadAttentionLoRA' in type(_m).__name__:
                                pass  # handled separately
                    # Direct LoRA merge undo: in eval() mode weights are merged (fp32 + fp16 → fp32),
                    # but autocast expects fp16 input × fp16 weight. Restore the base fp16 weight.
                    for _m in coop_lora_model.modules():
                        if hasattr(_m, 'merged') and hasattr(_m, 'sub_lora_data') and _m.merged:
                            _m.sub_lora_data()
                            _m.merged = False
                    _eqn = F.normalize(_eqp, dim=-1)
                    # Unweighted prediction (used for recovery/destructive accounting).
                    _elogits = 4 * _eqn.mean(dim=1) @ _etn.t() if n_support == 5 else 2 * _eqn.mean(dim=1) @ _etn.t()
                    _et1 = _elogits.argmax(dim=1)
                    _et2 = _elogits.masked_fill(F.one_hot(_et1, n_way).bool(), float('-inf')).argmax(dim=1)
                    pred_unweighted = _elogits.argmax(dim=1)

                    # === Score mode dispatch ===
                    tir_mode = getattr(params, 'tir_score_mode', 'cosine')
                    tir_norm = getattr(params, 'tir_score_norm', 'rank')
                    if tir_mode == 'cosine':
                        _em = compute_tir_scores(
                            _eqp.float(), oracle_sup_proto, None,
                            _et1, _et2, score_mode='cosine')
                    elif tir_mode == 'patch_cov':
                        _em = compute_tir_scores(
                            _eqp.float(), None, oracle_stats,
                            _et1, _et2,
                            score_mode='patch_cov',
                            cov_type=getattr(params, 'oracle_cov_type', 'diagonal'))
                    else:
                        raise ValueError(f"Unknown tir_score_mode: {tir_mode}")

                    # Shared downstream: per-image normalize → softmax weight → aggregate → classify.
                    _eoutput, _eagg, _ediag = apply_tir_reweighting(
                        _eqp, _em,
                        normalize_mode=tir_norm,
                        weight_temperature=getattr(params, 'oracle_infer_tau', 0.1),
                        logit_scale=(4.0 if n_support == 5 else 2.0),
                        text_features=_etext.float(),
                    )
                    output = _eoutput

                    # === Diagnostics (spec §9) ===
                    # Recovery / destructive
                    pred_tir = output.argmax(dim=1)
                    _truth = torch.arange(n_way).repeat_interleave(n_query).cuda()
                    _correct_unweighted = (pred_unweighted == _truth)
                    _correct_tir = (pred_tir == _truth)
                    _recovery = int((~_correct_unweighted & _correct_tir).sum().item())
                    _destructive = int((_correct_unweighted & ~_correct_tir).sum().item())

                    # Margin statistics
                    _mstats = {
                        'margin_raw_mean': _ediag['margin_raw_mean'],
                        'margin_raw_std': _ediag['margin_raw_std'],
                        'margin_raw_min': _ediag['margin_raw_min'],
                        'margin_raw_max': _ediag['margin_raw_max'],
                        'margin_norm_mean': _ediag['margin_norm_mean'],
                        'margin_norm_std': _ediag['margin_norm_std'],
                        'weight_entropy': _ediag['weight_entropy'],
                        'recovery': _recovery,
                        'destructive': _destructive,
                    }

                    # Top-k overlap requires computing the OTHER score on the same image.
                    # We only do this for the first 50 episodes to limit cost.
                    if not hasattr(params, '_tir_episode_counter'):
                        params._tir_episode_counter = 0
                        params._tir_overlap_records = []
                    params._tir_episode_counter += 1
                    if params._tir_episode_counter <= 50:
                        _other_mode = 'patch_cov' if tir_mode == 'cosine' else 'cosine'
                        try:
                            if _other_mode == 'cosine':
                                _em_other = compute_tir_scores(
                                    _eqp.float(), oracle_sup_proto, None,
                                    _et1, _et2, score_mode='cosine')
                            else:
                                _em_other = compute_tir_scores(
                                    _eqp.float(), None, oracle_stats,
                                    _et1, _et2, score_mode='patch_cov',
                                    cov_type=getattr(params, 'oracle_cov_type', 'diagonal'))
                            overlap = patch_score_statistics(_em, _em_other)
                            params._tir_overlap_records.append({
                                'episode': params._tir_episode_counter,
                                'primary_mode': tir_mode,
                                **overlap,
                            })
                        except Exception:
                            pass

                    # Print first-episode diagnostic summary (spec §11)
                    if not hasattr(params, '_tir_diag_printed'):
                        params._tir_diag_printed = True
                        print(f'[TIR-DIAG] mode={tir_mode} norm={tir_norm} recovery={_recovery} destructive={_destructive}')
                        _m_norm_print = normalize_margin_per_image(_em, tir_norm) if tir_norm != 'none' else _em
                        for _pi in range(min(2, _eqp.shape[0])):
                            for _pj in [0, 50, 100]:
                                print(f'  patch[{_pj}] raw_margin={_em[_pi,_pj].item():+.4f} '
                                      f'normalized={_m_norm_print[_pi,_pj].item():+.4f}')
                        if tir_mode == 'patch_cov' and oracle_stats is not None:
                            from tir_cov_margin import covariance_condition_stats
                            _cov_cond = covariance_condition_stats(oracle_stats, eps=getattr(params, 'oracle_epsilon', 1e-4))
                            print(f'[TIR-DIAG] cov_cond: max={_cov_cond["cond_max"]:.2e} '
                                  f'min={_cov_cond["cond_min"]:.2e} '
                                  f'min_eigval={_cov_cond["min_eigval_proxy"]:.2e} '
                                  f'nan={_cov_cond["has_nan"]} inf={_cov_cond["has_inf"]}')

                    # Stash on params so the outer log path can aggregate.
                    if not hasattr(params, '_tir_episode_stats'):
                        params._tir_episode_stats = []
                    params._tir_episode_stats.append(_mstats)
            except Exception as e:
                import traceback
                print(f'[Oracle infer] failed: {e}')
                traceback.print_exc()

        # Clear TCE parameters after evaluation
        if tce_enabled:
            params.aux_container.pop('tce_layers', None)
            params.aux_container.pop('tce_alpha', None)
            params.aux_container.pop('tce_mode', None)
            params.aux_container.pop('tce_text_features', None)
            params.aux_container.pop('tce_labels', None)
        cls_output = None
        patch_output = None
        cls_patch_output = None
        layerwise_cls_output = None
        layerwise_patch_output = None
        if params.analysis_cls_patch:
            with torch.no_grad():
                with autocast_context():
                    text_features = _build_text_features(coop_lora_model, params)
                    cls_features, patch_mean_features, cls_patch_mean_features = _extract_visual_features(coop_lora_model, x_b_i.cuda(), params)
                logit_scale = 4 if params.n_shot == 5 else 2
                cls_output = _compute_logits(cls_features, text_features, logit_scale)
                patch_output = _compute_logits(patch_mean_features, text_features, logit_scale)
                cls_patch_output = _compute_logits(cls_patch_mean_features, text_features, logit_scale)
        if params.analysis_layerwise_cls_patch:
            with torch.no_grad():
                with autocast_context():
                    text_features = _build_text_features(coop_lora_model, params)
                    layerwise_cls_features, layerwise_patch_mean_features, layerwise_patches_raw = _extract_layerwise_visual_features(
                        coop_lora_model, x_b_i.cuda(), params
                    )
                    topk_values = _parse_topk_list(params)
                    layerwise_topk_features = _compute_layerwise_topk_patch_features(
                        layerwise_cls_features, layerwise_patches_raw, topk_values
                    )
                logit_scale = 4 if params.n_shot == 5 else 2
                layerwise_cls_output = torch.einsum('lbd,cd->lbc', layerwise_cls_features, text_features) * logit_scale
                layerwise_patch_output = torch.einsum('lbd,cd->lbc', layerwise_patch_mean_features, text_features) * logit_scale
                layerwise_topk_output = {
                    k: torch.einsum('lbd,cd->lbc', features, text_features) * logit_scale
                    for k, features in layerwise_topk_features.items()
                }
        if params.analysis_proto_stats:
            with torch.no_grad():
                with autocast_context():
                    text_features = _build_text_features(coop_lora_model, params)
                    representation_names = _parse_representation_list(params)
                    support_features, support_cls_tokens, _ = _extract_lastlayer_feature_family(
                        coop_lora_model,
                        support_eval_x.cuda(),
                        params,
                        _parse_topk_list(params),
                        return_tokens=True,
                    )
                    query_features, query_cls_tokens, query_patch_tokens = _extract_lastlayer_feature_family(
                        coop_lora_model,
                        x_b_i.cuda(),
                        params,
                        _parse_topk_list(params),
                        return_tokens=True,
                    )
                    if 'top4_sc' in representation_names and 'top4' in support_features:
                        support_features['top4_sc'] = support_features['top4']
                        query_features['top4_sc'] = _compute_support_consistent_topk_query_features(
                            query_cls_tokens,
                            query_patch_tokens,
                            support_cls_tokens,
                            text_features,
                            n_way,
                            n_support,
                            4,
                            params.analysis_support_consistency_disagree_weight,
                        )
                    if 'top4_da' in representation_names:
                        support_features.setdefault('top4_da', support_features.get('top4', support_features.get('cls')))
                        query_features['top4_da'] = _compute_topk_weighted_features(
                            query_cls_tokens,
                            query_patch_tokens,
                            text_features,
                            4,
                            query_labels=y_query,
                            deattract_weight=params.analysis_topk_deattract_weight,
                            use_wrong_text_deattract=True,
                            deattract_threshold=params.analysis_topk_deattract_margin,
                        )
                    support_features = _filter_feature_family(support_features, representation_names)
                    query_features = _filter_feature_family(query_features, representation_names)
                episode_proto_stats, episode_confusion_rows = _compute_proto_stability_stats(
                    support_features,
                    query_features,
                    text_features,
                    y_query,
                    n_way,
                    n_support,
                    params.analysis_proto_resample_trials,
                    batch_classnames,
                )
                for confusion_row in episode_confusion_rows:
                    confusion_row.update({
                        'episode': i,
                        'dataset': dataset,
                        'shot': params.n_shot,
                        'seed': params.seed,
                    })
                    confusion_rows.append(confusion_row)
                for name, values in episode_proto_stats.items():
                    proto_stats_all.setdefault(name, {key: [] for key in values.keys()})
                    for key, value in values.items():
                        proto_stats_all[name].setdefault(key, [])
                        proto_stats_all[name][key].append(value)
                    row = {
                        'episode': i,
                        'dataset': dataset,
                        'shot': params.n_shot,
                        'seed': params.seed,
                        'representation': name,
                    }
                    for key, value in values.items():
                        row[key] = round(value, 6)
                    proto_rows.append(row)
        if params.analysis_patch_text_overlap:
            with torch.no_grad():
                with autocast_context():
                    text_features = _build_text_features(coop_lora_model, params)
                    topk_values = _parse_topk_list(params)
                    support_layerwise_cls, _, support_layerwise_patches = _extract_layerwise_visual_features(
                        coop_lora_model,
                        support_eval_x.cuda(),
                        params,
                    )
                    query_layerwise_cls, _, query_layerwise_patches = _extract_layerwise_visual_features(
                        coop_lora_model,
                        x_b_i.cuda(),
                        params,
                    )
                patch_text_overlap_rows.extend(
                    _compute_patch_text_overlap_rows(
                        support_layerwise_cls,
                        support_layerwise_patches,
                        text_features,
                        'support',
                        i,
                        dataset,
                        params,
                        topk_values,
                    )
                )
                patch_text_overlap_rows.extend(
                    _compute_patch_text_overlap_rows(
                        query_layerwise_cls,
                        query_layerwise_patches,
                        text_features,
                        'query',
                        i,
                        dataset,
                        params,
                        topk_values,
                    )
                )
>>>>>>> Stashed changes

        # output = evaluate(args, model, batch_classnames, x_b_i.cuda())
        topk_scores, topk_labels = output.data.topk(1, 1, True, True)
        topk_ind = topk_labels.cpu().numpy()
        
        log_str = dataset + ' iteration %d/%d :'%(i, iter_num)

        top1_correct = np.sum(topk_ind[:,0] == y_query)
        correct_this, count_this = float(top1_correct), len(y_query)
        acc_all.append((correct_this/ count_this *100))
<<<<<<< Updated upstream
        
        acc_all_np = np.asarray(acc_all); acc_mean = np.mean(acc_all_np); acc_std = np.std(acc_all_np)
        log_str = log_str + ' Query Acc = %4.2f, Avg Acc = %4.2f%% +- %4.2f%%'%(correct_this/ count_this *100, acc_mean, 1.96 * acc_std/np.sqrt(total_num+1))
=======

        if rw_cpac_enabled or rw_cpac_align or rw_cpac_dc:
            with torch.no_grad():
                anchor_drift = rw_cpac_diag.get('anchor_drift', 0.0)
                structure_drift = rw_cpac_diag.get('structure_drift', 0.0)
                mean_risk = rw_cpac_diag.get('mean_risk', 0.0)
                max_risk = rw_cpac_diag.get('max_risk', 0.0)
                risk_std = rw_cpac_diag.get('risk_std', 0.0)
                risk_gini = rw_cpac_diag.get('risk_gini', 0.0)
                risk_entropy = rw_cpac_diag.get('risk_entropy', 0.0)
                top1_risk_mean = rw_cpac_diag.get('top1_risk_mean', 0.0)
                # DC-CPAC alpha stats
                mean_alpha = 0.0
                max_alpha = 0.0
                if rw_cpac_dc and dc_gate_logits is not None:
                    alphas = params.rw_cpac_alpha_max * torch.sigmoid(dc_gate_logits)
                    mean_alpha = float(alphas.mean().item())
                    max_alpha = float(alphas.max().item())
            row = {
                'episode': i,
                'dataset': dataset,
                'shot': params.n_shot,
                'seed': params.seed,
                'method': 'dc_cpac' if rw_cpac_dc else 'rw_cpac',
                'acc': round(correct_this / count_this * 100, 6),
                'loss_ce': round(float(np.mean(epoch_loss)) if epoch_loss else 0.0, 6),
                'loss_comp': round(float(np.mean(rw_cpac_comp_losses)) if rw_cpac_comp_losses else 0.0, 6),
                'loss_preserve': round(float(np.mean(rw_cpac_preserve_losses)) if rw_cpac_preserve_losses else 0.0, 6),
                'loss_struct': round(float(np.mean(rw_cpac_struct_losses)) if rw_cpac_struct_losses else 0.0, 6),
                'anchor_drift': round(anchor_drift, 6),
                'structure_drift': round(structure_drift, 6),
                'mean_risk': round(mean_risk, 6),
                'risk_std': round(risk_std, 6),
                'max_risk': round(max_risk, 6),
                'risk_gini': round(risk_gini, 6),
                'risk_entropy': round(risk_entropy, 6),
                'top1_risk_mean': round(top1_risk_mean, 6),
                'mean_alpha': round(mean_alpha, 6),
                'max_alpha': round(max_alpha, 6),
            }
            rw_cpac_rows.append(row)
            # Save pair-level diagnostics
            pair_rows = rw_cpac_diag.get('pair_rows', [])
            if pair_rows:
                for pr in pair_rows:
                    pr.update({'episode': i, 'dataset': dataset, 'shot': params.n_shot, 'seed': params.seed})
                rw_cpac_pair_rows.extend(pair_rows)

        # MAPS/MFSS diagnostic
        if margin_mode != 'none' and margin_support_prototypes is not None:
            with torch.no_grad():
                text_f32 = params.aux_container.get('txt_feat', None)
                if text_f32 is None:
                    text_f32 = _build_text_features(coop_lora_model, params)
                text_f32 = text_f32.float()
                proto_f32 = margin_support_prototypes.float()
                if margin_mode == 'maps':
                    _, margin_diag = apply_maps(proto_f32, text_f32, params.margin_alpha)
                else:
                    _, margin_diag = apply_mfss(proto_f32, text_f32, params.margin_alpha, params.margin_tau)
                margin_rows.append({
                    'episode': i,
                    'dataset': dataset,
                    'shot': params.n_shot,
                    'seed': params.seed,
                    'method': margin_mode,
                    'acc': round(correct_this / count_this * 100, 6),
                    'alpha': params.margin_alpha,
                    'margin_before': round(margin_diag['mean_margin_before'], 6),
                    'margin_after': round(margin_diag['mean_margin_after'], 6),
                    'margin_gain': round(margin_diag['margin_gain'], 6),
                })

        if cls_output is not None and patch_output is not None and cls_patch_output is not None:
            cls_pred = cls_output.data.topk(1, 1, True, True)[1].cpu().numpy()
            patch_pred = patch_output.data.topk(1, 1, True, True)[1].cpu().numpy()
            cls_patch_pred = cls_patch_output.data.topk(1, 1, True, True)[1].cpu().numpy()
            cls_acc = float(np.sum(cls_pred[:, 0] == y_query) / count_this * 100)
            patch_acc = float(np.sum(patch_pred[:, 0] == y_query) / count_this * 100)
            cls_patch_acc = float(np.sum(cls_patch_pred[:, 0] == y_query) / count_this * 100)
            cls_acc_all.append(cls_acc)
            patch_acc_all.append(patch_acc)
            cls_patch_acc_all.append(cls_patch_acc)
            analysis_rows.append({
                'episode': i,
                'dataset': dataset,
                'shot': params.n_shot,
                'seed': params.seed,
                'alpha': round(float(params.analysis_cls_patch_alpha), 6),
                'finetuned_acc': round(correct_this / count_this * 100, 6),
                'cls_acc': round(cls_acc, 6),
                'patch_mean_acc': round(patch_acc, 6),
                'cls_patch_mean_acc': round(cls_patch_acc, 6),
                'cls_minus_patch': round(cls_acc - patch_acc, 6),
                'cls_patch_minus_cls': round(cls_patch_acc - cls_acc, 6),
                'cls_patch_minus_patch': round(cls_patch_acc - patch_acc, 6),
            })
        elif layerwise_cls_output is not None and layerwise_patch_output is not None:
            layer_count = int(layerwise_cls_output.shape[0])
            if not layerwise_cls_acc_all:
                layerwise_cls_acc_all = [[] for _ in range(layer_count)]
                layerwise_patch_acc_all = [[] for _ in range(layer_count)]
                layerwise_topk_acc_all = {
                    k: [[] for _ in range(layer_count)]
                    for k in sorted(layerwise_topk_output.keys())
                }
            for layer_idx in range(layer_count):
                cls_pred = layerwise_cls_output[layer_idx].data.topk(1, 1, True, True)[1].cpu().numpy()
                patch_pred = layerwise_patch_output[layer_idx].data.topk(1, 1, True, True)[1].cpu().numpy()
                cls_acc = float(np.sum(cls_pred[:, 0] == y_query) / count_this * 100)
                patch_acc = float(np.sum(patch_pred[:, 0] == y_query) / count_this * 100)
                layerwise_cls_acc_all[layer_idx].append(cls_acc)
                layerwise_patch_acc_all[layer_idx].append(patch_acc)
                row = {
                    'episode': i,
                    'dataset': dataset,
                    'shot': params.n_shot,
                    'seed': params.seed,
                    'layer': layer_idx + 1,
                    'cls_acc': round(cls_acc, 6),
                    'patch_mean_acc': round(patch_acc, 6),
                    'cls_minus_patch': round(cls_acc - patch_acc, 6),
                }
                for k, topk_output in sorted(layerwise_topk_output.items()):
                    topk_pred = topk_output[layer_idx].data.topk(1, 1, True, True)[1].cpu().numpy()
                    topk_acc = float(np.sum(topk_pred[:, 0] == y_query) / count_this * 100)
                    layerwise_topk_acc_all[k][layer_idx].append(topk_acc)
                    row[f'top{k}_patch_acc'] = round(topk_acc, 6)
                    row[f'top{k}_minus_patch'] = round(topk_acc - patch_acc, 6)
                    row[f'top{k}_minus_cls'] = round(topk_acc - cls_acc, 6)
                layerwise_rows.append(row)
        
        acc_all_np = np.asarray(acc_all); acc_mean = np.mean(acc_all_np); acc_std = np.std(acc_all_np)
        log_str = log_str + ' Query Acc = %4.2f, Avg Acc = %4.2f%% +- %4.2f%%'%(correct_this/ count_this *100, acc_mean, 1.96 * acc_std/np.sqrt(total_num+1))
        if cls_output is not None and patch_output is not None and cls_patch_output is not None:
            cls_acc_np = np.asarray(cls_acc_all)
            patch_acc_np = np.asarray(patch_acc_all)
            cls_patch_acc_np = np.asarray(cls_patch_acc_all)
            log_str = (
                log_str
                + ' | CLS = %4.2f%% +- %4.2f%%'
                % (cls_acc_np.mean(), 1.96 * cls_acc_np.std() / np.sqrt(len(cls_acc_np)))
                + ' | PatchMean = %4.2f%% +- %4.2f%%'
                % (patch_acc_np.mean(), 1.96 * patch_acc_np.std() / np.sqrt(len(patch_acc_np)))
                + ' | CLS+PatchMean(a=%0.1f) = %4.2f%% +- %4.2f%%'
                % (float(params.analysis_cls_patch_alpha),
                   cls_patch_acc_np.mean(), 1.96 * cls_patch_acc_np.std() / np.sqrt(len(cls_patch_acc_np)))
            )
        elif layerwise_cls_output is not None and layerwise_patch_output is not None:
            last_cls_np = np.asarray(layerwise_cls_acc_all[-1])
            last_patch_np = np.asarray(layerwise_patch_acc_all[-1])
            best_cls_mean = max(np.mean(layer_accs) for layer_accs in layerwise_cls_acc_all)
            best_patch_mean = max(np.mean(layer_accs) for layer_accs in layerwise_patch_acc_all)
            log_str = (
                log_str
                + ' | L12 CLS = %4.2f%% +- %4.2f%%'
                % (last_cls_np.mean(), 1.96 * last_cls_np.std() / np.sqrt(len(last_cls_np)))
                + ' | L12 PatchMean = %4.2f%% +- %4.2f%%'
                % (last_patch_np.mean(), 1.96 * last_patch_np.std() / np.sqrt(len(last_patch_np)))
                + ' | BestCLS = %4.2f%% | BestPatch = %4.2f%%'
                % (best_cls_mean, best_patch_mean)
            )
            for k in sorted(layerwise_topk_acc_all.keys()):
                last_topk_np = np.asarray(layerwise_topk_acc_all[k][-1])
                best_topk_mean = max(np.mean(layer_accs) for layer_accs in layerwise_topk_acc_all[k])
                log_str = (
                    log_str
                    + ' | L12 Top%d = %4.2f%% +- %4.2f%%'
                    % (k, last_topk_np.mean(), 1.96 * last_topk_np.std() / np.sqrt(len(last_topk_np)))
                    + ' | BestTop%d = %4.2f%%'
                    % (k, best_topk_mean)
                )
        if params.analysis_proto_stats and proto_rows:
            latest_proto_rows = [row for row in proto_rows if row['episode'] == i]
            latest_proto_rows = sorted(latest_proto_rows, key=lambda row: row['representation'])
            proto_log = []
            for row in latest_proto_rows:
                proto_log.append(
                    '%s intra=%0.4f inter=%0.4f loo=%0.4f flip=%0.4f txt_margin=%0.4f proto_margin=%0.4f'
                    % (
                        row['representation'],
                        row['intra_class_similarity'],
                        row['inter_class_prototype_similarity'],
                        row['leave_one_out_shift_mean'],
                        row['resample_prediction_flip_rate'],
                        row['query_text_margin'],
                        row['query_prototype_margin_mean'],
                    )
                )
            log_str = log_str + ' | ProtoStats: ' + ' ; '.join(proto_log)
        if pbt_diag:
            method = pbt_diag.get('method', 'pbt')
            if method == 'rg_pbt':
                log_str = (
                    log_str
                    + ' | RG gate=%.3f t1d=%.3f t2d=%.3f amb=%.4f tnorm=%.4f fun=%.4f chg=%.3f R1=%.4f R2=%.4f'
                    % (pbt_diag['gate_ratio'], pbt_diag['top1_dir_ratio'],
                       pbt_diag['top2_dir_ratio'], pbt_diag['amb_weight_mean'],
                       pbt_diag['transport_norm_mean'], pbt_diag['feature_update_norm_mean'],
                       pbt_diag['pred_changed_rate'], pbt_diag['R1_mean'], pbt_diag['R2_mean'])
                )
            else:
                log_str = (
                    log_str
                    + ' | PBT gate=%.3f amb=%.4f tnorm=%.4f fun=%.4f chg=%.3f'
                    % (pbt_diag['gate_ratio'], pbt_diag['amb_weight_mean'],
                       pbt_diag['transport_norm_mean'], pbt_diag['feature_update_norm_mean'],
                       pbt_diag['pred_changed_rate'])
                )
            if pbt_initial_logits is not None:
                pb = pbt_initial_logits.argmax(dim=1).cpu().numpy()
                pa = output.data.argmax(dim=1).cpu().numpy()
                y_q = np.array(y_query)
                cc = int(((pb == y_q) & (pa == y_q)).sum())
                cw = int(((pb == y_q) & (pa != y_q)).sum())
                wc = int(((pb != y_q) & (pa == y_q)).sum())
                ww = int(((pb != y_q) & (pa != y_q)).sum())
                log_str = log_str + ' | CC=%d CW=%d WC=%d WW=%d net=%d' % (cc, cw, wc, ww, wc - cw)
>>>>>>> Stashed changes
        log(out, log_str)
        '''
        for ii in range(12):
            print(np.mean(params.aux_container['values_%d'%ii]))
        print('*'*40)
        '''
        
        if total_num % 100 == 0:
            acc_all_np = np.asarray(acc_all)
            acc_mean = np.mean(acc_all_np)
            acc_std = np.std(acc_all_np)
            #print(dataset, '|', total_num, '/', iter_num, ' Acc = %4.2f%% +- %4.2f%%' %(acc_mean, 1.96 * acc_std/np.sqrt(total_num+1)))
            print_str = str(dataset) + ' | ' + str(total_num) +  ' / ' + str(iter_num) + ' Acc = %4.2f%% +- %4.2f%%'%(acc_mean, 1.96 * acc_std/np.sqrt(total_num+1)); log(out, print_str)

        total_num = total_num + 1
        ####################

    acc_all = np.asarray(acc_all)
    acc_mean = np.mean(acc_all)
    acc_std = np.std(acc_all)
    log_str = dataset[:4] + ' %d Test Acc = %4.2f%% +- %4.2f%%' %(iter_num,  acc_mean, 1.96* acc_std/np.sqrt(iter_num))
<<<<<<< Updated upstream
=======

    # === TIR min-experiment JSON dump (spec §9, §十三) ===
    _tir_stats = getattr(params, '_tir_episode_stats', None)
    if _tir_stats is not None and len(_tir_stats) > 0:
        try:
            import json
            # NOTE: do NOT re-import `os` here — it shadows the module-level
            # os import and breaks earlier `os.path.exists(...)` / `os.path.join(...)` calls.
            _tir_dir = f'analysis/tir_min/{dataset}/seed{params.seed}'
            os.makedirs(_tir_dir, exist_ok=True)
            _tir_mode = getattr(params, 'tir_score_mode', 'cosine')
            _tir_norm = getattr(params, 'tir_score_norm', 'rank')
            _out = {
                'dataset': dataset,
                'n_shot': params.n_shot,
                'seed': params.seed,
                'tir_score_mode': _tir_mode,
                'tir_score_norm': _tir_norm,
                'oracle_cov_type': getattr(params, 'oracle_cov_type', 'diagonal'),
                'oracle_epsilon': getattr(params, 'oracle_epsilon', 1e-4),
                'oracle_shrinkage_lambda': getattr(params, 'oracle_shrinkage_lambda', 0.5),
                'oracle_infer_tau': getattr(params, 'oracle_infer_tau', 0.1),
                'overall_acc': float(acc_mean),
                'overall_acc_std': float(acc_std),
                'n_episodes': len(acc_all),
                'recovery_total': int(sum(s['recovery'] for s in _tir_stats)),
                'destructive_total': int(sum(s['destructive'] for s in _tir_stats)),
                'margin_raw_mean': float(np.mean([s['margin_raw_mean'] for s in _tir_stats])),
                'margin_raw_std': float(np.mean([s['margin_raw_std'] for s in _tir_stats])),
                'margin_norm_mean': float(np.mean([s['margin_norm_mean'] for s in _tir_stats])),
                'margin_norm_std': float(np.mean([s['margin_norm_std'] for s in _tir_stats])),
                'weight_entropy_mean': float(np.mean([s['weight_entropy'] for s in _tir_stats])),
            }
            _overlap = getattr(params, '_tir_overlap_records', None)
            if _overlap:
                _out['topk32_jaccard_cos_vs_cov'] = float(np.mean([r['jaccard_topk'] for r in _overlap]))
                _out['topk32_jaccard_n_records'] = len(_overlap)
            _out_path = os.path.join(_tir_dir, f'tir_{_tir_mode}.json')
            with open(_out_path, 'w') as _f:
                json.dump(_out, _f, indent=2)
            log_str = log_str + f' | TIR({_tir_mode}/{_tir_norm}): R={_out["recovery_total"]} D={_out["destructive_total"]} overlap@32={_out.get("topk32_jaccard_cos_vs_cov", float("nan")):.3f}'
            print(f'[TIR-MIN] wrote {_out_path}')
        except Exception as e:
            print(f'[TIR-MIN] dump failed: {e}')
    if params.analysis_cls_patch and cls_acc_all and patch_acc_all and cls_patch_acc_all:
        cls_acc_np = np.asarray(cls_acc_all)
        patch_acc_np = np.asarray(patch_acc_all)
        cls_patch_acc_np = np.asarray(cls_patch_acc_all)
        _append_cls_patch_analysis(params, dataset, analysis_rows)
        log_str = (
            log_str
            + ' | CLS = %4.2f%% +- %4.2f%%'
            % (cls_acc_np.mean(), 1.96 * cls_acc_np.std() / np.sqrt(len(cls_acc_np)))
            + ' | PatchMean = %4.2f%% +- %4.2f%%'
            % (patch_acc_np.mean(), 1.96 * patch_acc_np.std() / np.sqrt(len(patch_acc_np)))
            + ' | CLS+PatchMean(a=%0.1f) = %4.2f%% +- %4.2f%%'
            % (float(params.analysis_cls_patch_alpha),
               cls_patch_acc_np.mean(), 1.96 * cls_patch_acc_np.std() / np.sqrt(len(cls_patch_acc_np)))
        )
    elif params.analysis_layerwise_cls_patch and layerwise_cls_acc_all and layerwise_patch_acc_all:
        _append_layerwise_cls_patch_analysis(params, dataset, layerwise_rows)
        summary_parts = []
        for layer_idx, (cls_accs, patch_accs) in enumerate(zip(layerwise_cls_acc_all, layerwise_patch_acc_all), start=1):
            cls_np = np.asarray(cls_accs)
            patch_np = np.asarray(patch_accs)
            part = (
                'L%d CLS=%4.2f Patch=%4.2f'
                % (layer_idx, cls_np.mean(), patch_np.mean())
            )
            for k in sorted(layerwise_topk_acc_all.keys()):
                topk_np = np.asarray(layerwise_topk_acc_all[k][layer_idx - 1])
                part += ' Top%d=%4.2f' % (k, topk_np.mean())
            summary_parts.append(part)
        log_str = log_str + ' | ' + ' ; '.join(summary_parts)
    if params.analysis_proto_stats and proto_rows:
        _append_proto_stats_analysis(params, dataset, proto_rows)
        _append_confusion_pair_analysis(params, dataset, confusion_rows)
        proto_parts = []
        for name in sorted(proto_stats_all.keys()):
            intra = np.mean(proto_stats_all[name]['intra_class_similarity'])
            inter = np.mean(proto_stats_all[name]['inter_class_prototype_similarity'])
            loo = np.mean(proto_stats_all[name]['leave_one_out_shift_mean'])
            flip = np.mean(proto_stats_all[name]['resample_prediction_flip_rate'])
            text_margin = np.mean(proto_stats_all[name]['query_text_margin'])
            proto_margin = np.mean(proto_stats_all[name]['query_prototype_margin_mean'])
            proto_parts.append(
                '%s intra=%0.4f inter=%0.4f loo=%0.4f flip=%0.4f txt_margin=%0.4f proto_margin=%0.4f'
                % (name, intra, inter, loo, flip, text_margin, proto_margin)
            )
        log_str = log_str + ' | ProtoStats: ' + ' ; '.join(proto_parts)
    if params.analysis_patch_text_overlap and patch_text_overlap_rows:
        _append_patch_text_overlap_analysis(params, dataset, patch_text_overlap_rows)
        last_layer_rows = [
            row for row in patch_text_overlap_rows
            if row['layer'] == 12 and row['split'] == 'query'
        ]
        if last_layer_rows:
            cls_top4_sum5 = np.mean([row.get('cls_top4_sum5_rate', 0.0) for row in last_layer_rows])
            cls_top4_sum1 = np.mean([row.get('cls_top4_sum1_rate', 0.0) for row in last_layer_rows])
            cls_top4_sum_mean = np.mean([row.get('cls_top4_sum_mean', 0.0) for row in last_layer_rows])
            log_str = (
                log_str
                + ' | PatchTextOverlap L12 query top4_sum=%0.4f top4_sum5=%0.4f top4_sum1=%0.4f'
                % (cls_top4_sum_mean, cls_top4_sum5, cls_top4_sum1)
            )
    if params.analysis_patch_learning_dynamics and patch_learning_dynamics_rows:
        _append_patch_learning_dynamics_analysis(params, dataset, patch_learning_dynamics_rows)
        last_layer_rows = [
            row for row in patch_learning_dynamics_rows
            if row['layer'] == 12 and row['split'] == 'query'
        ]
        if last_layer_rows:
            cls_top4_norm_delta = np.mean([row.get('delta_cls_top4_norm_mean', 0.0) for row in last_layer_rows])
            cls_top4_text_delta = np.mean([row.get('delta_cls_top4_text_max_sim_mean', 0.0) for row in last_layer_rows])
            sum5_norm_delta = np.mean([row.get('delta_sum5_norm_mean', 0.0) for row in last_layer_rows])
            sum1_norm_delta = np.mean([row.get('delta_sum1_norm_mean', 0.0) for row in last_layer_rows])
            log_str = (
                log_str
                + ' | PatchDyn L12 query dNorm top4=%0.4f sum5=%0.4f sum1=%0.4f dText top4=%0.4f'
                % (cls_top4_norm_delta, sum5_norm_delta, sum1_norm_delta, cls_top4_text_delta)
            )
    if params.analysis_semantic_drift and semantic_drift_rows:
        _append_semantic_drift_analysis(params, dataset, semantic_drift_rows)
        query_rows = [r for r in semantic_drift_rows if r['split'] == 'query']
        if query_rows:
            positive_rate = np.mean([1 if r['drift_type'] == 'positive' else 0 for r in query_rows])
            negative_rate = np.mean([1 if r['drift_type'] == 'negative' else 0 for r in query_rows])
            avg_delta_margin = np.mean([r['delta_margin'] for r in query_rows])
            avg_delta_correct = np.mean([r['delta_correct'] for r in query_rows])
            avg_delta_wrong = np.mean([r['delta_wrong'] for r in query_rows])
            pred_changed_rate = np.mean([r['pred_changed'] for r in query_rows])
            log_str = (
                log_str
                + ' | SemanticDrift query pos=%0.3f neg=%0.3f dMargin=%0.4f dCorrect=%0.4f dWrong=%0.4f predChg=%0.3f'
                % (positive_rate, negative_rate, avg_delta_margin, avg_delta_correct, avg_delta_wrong, pred_changed_rate)
            )
    if params.analysis_token_attribution and token_attribution_rows:
        _append_token_attribution_analysis(params, dataset, token_attribution_rows)
        _append_token_pair_attribution_analysis(params, dataset, token_pair_attribution_rows)
        last_layer_rows = [
            row for row in token_attribution_rows
            if row['layer'] == 12 and row['phase'] == 'post'
        ]
        if last_layer_rows:
            err_rate = np.mean([row.get('prototype_error_rate', 0.0) for row in last_layer_rows])
            top4_wrong_margin = np.mean([row.get('cls_top4_wrong_margin_error_mean', 0.0) for row in last_layer_rows])
            top4_overlap = np.mean([row.get('cls_top4_wrong_text_top_overlap_error_rate', 0.0) for row in last_layer_rows])
            log_str = (
                log_str
                + ' | TokenAttr L12 post err=%0.4f top4_wrong_margin=%0.4f top4_wrong_overlap=%0.4f'
                % (err_rate, top4_wrong_margin, top4_overlap)
            )
    if (rw_cpac_enabled or rw_cpac_align or rw_cpac_dc) and rw_cpac_rows:
        rw_cpac_out_dir = os.path.join('output', 'rw_cpac_v2', dataset)
        os.makedirs(rw_cpac_out_dir, exist_ok=True)
        rw_cpac_tag = 'dc_cpac' if rw_cpac_dc else ('align' if rw_cpac_align else 'rw_cpac')
        # Add hyperparameter suffix for distinguishing experiments
        if rw_cpac_dc:
            rw_cpac_tag = f'dc_cpac_amax{params.rw_cpac_alpha_max}_lg{params.rw_cpac_lambda_gate}'
        rw_cpac_csv = os.path.join(
            rw_cpac_out_dir,
            f'{rw_cpac_tag}_shot{params.n_shot}_seed{params.seed}.csv'
        )
        with open(rw_cpac_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rw_cpac_rows[0].keys()))
            writer.writeheader()
            writer.writerows(rw_cpac_rows)
        # Write pair-level diagnostics
        if rw_cpac_pair_rows:
            pair_csv = os.path.join(
                rw_cpac_out_dir,
                f'{rw_cpac_tag}_pairs_shot{params.n_shot}_seed{params.seed}.csv'
            )
            with open(pair_csv, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rw_cpac_pair_rows[0].keys()))
                writer.writeheader()
                writer.writerows(rw_cpac_pair_rows)
        accs = [r['acc'] for r in rw_cpac_rows]
        anchor_drifts = [r['anchor_drift'] for r in rw_cpac_rows]
        structure_drifts = [r['structure_drift'] for r in rw_cpac_rows]
        mean_risks = [r['mean_risk'] for r in rw_cpac_rows]
        log_str = (
            log_str
            + ' | RW-CPAC acc=%4.2f%% anchor_drift=%0.4f struct_drift=%0.4f mean_risk=%0.4f'
            % (np.mean(accs), np.mean(anchor_drifts), np.mean(structure_drifts), np.mean(mean_risks))
        )
    if margin_mode != 'none' and margin_rows:
        margin_out_dir = os.path.join('output', 'margin_sharpen', dataset)
        os.makedirs(margin_out_dir, exist_ok=True)
        margin_csv = os.path.join(
            margin_out_dir,
            f'{margin_mode}_alpha{params.margin_alpha}_shot{params.n_shot}_seed{params.seed}.csv'
        )
        with open(margin_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(margin_rows[0].keys()))
            writer.writeheader()
            writer.writerows(margin_rows)
        accs = [r['acc'] for r in margin_rows]
        gains = [r['margin_gain'] for r in margin_rows]
        log_str = (
            log_str
            + ' | %s acc=%4.2f%% margin_gain=%0.4f'
            % (margin_mode.upper(), np.mean(accs), np.mean(gains))
        )
>>>>>>> Stashed changes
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
    remove_featurefile = True

    if(params.dataset == 'multi'):
        all_dataset = []
        # all_dataset = ['CropDiseases', 'EuroSAT', 'ISIC2018', 'ChestX']
        #, 'cub', 'cars', 'places', 'plantae']
        # all_dataset = ['cub', 'cars', 'places', 'plantae']
        for test_dataset in all_dataset:
            params.dataset = test_dataset
            acc = finetune(params, test_dataset)

    else:
        acc = finetune(params, params.dataset)
