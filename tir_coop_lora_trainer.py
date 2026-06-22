import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable
import torch.optim
import random
import os
import json
import pandas as pd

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

import os


_tokenizer = _Tokenizer()


class TIRModule(nn.Module):
    """
    Token Importance Recalibration Module
    Paper: Dynamically re-weights tokens based on their relevance with target-domain classes
    Suppresses sink tokens (Sum=5) and enhances discriminative tokens (Sum=1)

    score_mode:
        - 'sum': original paper method (count how many classes attend to each token)
        - 'margin': margin score = pos_sim - max_neg_sim (discriminativeness measure)
        - 'margin_rank': relative ranking + negative margin suppression
    """
    def __init__(self, visual_dim=768, text_dim=512, alpha=3.0, beta=0.5, topk_ratio=0.3,
                 inhibit=True, enhance=True, score_mode='sum', temperature=1.0, topk_neg_k=1,
                 high_ratio=0.33, low_ratio=0.33, tier_scale=1.0, weight_map='linear',
                 competition_metric='dominant', consistency_mode='alone', consistency_alpha=0.5,
                 fisher_M0=1.5, fisher_tau_M=0.5, fisher_alpha=0.3):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.topk_ratio = topk_ratio
        self.inhibit = inhibit
        self.enhance = enhance
        self.score_mode = score_mode
        self.temperature = temperature
        self.topk_neg_k = topk_neg_k
        self.high_ratio = high_ratio
        self.low_ratio = low_ratio
        self.tier_scale = tier_scale
        self.weight_map = weight_map
        self.competition_metric = competition_metric
        self.consistency_mode = consistency_mode
        self.consistency_alpha = consistency_alpha
        # Fisher directional margin calibration (margin_fisher_calib / margin_fisher_add)
        self.fisher_M0 = fisher_M0
        self.fisher_tau_M = fisher_tau_M
        self.fisher_alpha = fisher_alpha
        self.proj = nn.Linear(visual_dim, text_dim)
        self.ln = nn.LayerNorm(visual_dim)

    def forward(self, visual_tokens, text_embeddings, params=None):
        """
        visual_tokens: [B, M, D_v] - B=batch, M=token数, D_v=视觉维度
        text_embeddings: [K, D_t] - K=类数, D_t=文本维度
        params: optional Params object with aux_container (used by margin_mahalanobis to
                retrieve pre-computed class statistics via 'tir_class_stats').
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
            m = margin_scores.float()

            if self.weight_map == 'sigmoid':
                w = 1 + self.beta * (1 - 2 * torch.sigmoid((m - self.alpha) / self.temperature))
            elif self.weight_map == 'softplus':
                sp_a = F.softplus(torch.tensor(self.alpha, dtype=torch.float32, device=m.device))
                raw = sp_a - F.softplus(m)
                w = 1 + self.beta * raw / (sp_a + 1e-8)
            elif self.weight_map == 'relu_norm':
                raw = F.relu(self.alpha - m)
                w = 1 + self.beta * raw / (raw.max() + 1e-8)
            elif self.weight_map == 'exp_norm':
                raw = torch.exp(-(m - self.alpha) / self.temperature)
                w = 1 + self.beta * raw / (raw.mean() + 1e-8)
            else:
                weights = torch.ones(B, M, dtype=m.dtype, device=visual_tokens.device)
                mask = m > 0
                if self.inhibit and self.enhance:
                    weights[mask] = 1 - self.beta * (m[mask] - self.alpha)
                elif self.inhibit and not self.enhance:
                    weights[mask] = 1 - self.beta * m[mask]
                elif not self.inhibit and self.enhance:
                    weights = torch.where(mask,
                                          1 + self.beta * (self.alpha - m),
                                          torch.ones_like(m))
                else:
                    weights = torch.ones_like(m)
                w = weights

            weights = w.to(margin_scores.dtype)

        elif self.score_mode == 'margin_mahalanobis':
            # Covariance-aware patch margin.
            #
            # For each patch z_p, we compute the per-class Mahalanobis distance using
            # class statistics (mean μ_c, diagonal covariance Σ_c) estimated from the
            # support set in the same projection space:
            #
            #   D_c(z_p) = (z_p - μ_c)^T Σ_c^{-1} (z_p - μ_c)
            #
            # Then we find c1 = argmin_c D_c(z_p) and c2 = runner-up, and define
            #   margin = D_{c2}(z_p) - D_{c1}(z_p)     (larger = clearer class membership)
            #
            # NOTE: c1/c2 are taken from the same cosine-based top-1/top-2 selection as
            # the `margin` mode (so the only change vs cosine-margin is the score formula).
            # This guarantees a fair apples-to-apples comparison.
            #
            # Class statistics must be passed in via `params.aux_container['tir_class_stats']`
            # as a dict with keys: 'class_mean' [K, D], 'class_cov_diag' [K, D], 'epsilon'.
            class_stats = params.aux_container.get('tir_class_stats', None) if (params is not None and hasattr(params, 'aux_container')) else None
            # If class_stats covers more classes than the current episode, slice to the
            # episode's active classes via `tir_active_class_indices` (a list of original-class
            # indices of length n_way). Without this, top-1/top-2 indices in [0, n_way-1]
            # would index into a too-large mu_c.
            if class_stats is not None and 'tir_active_class_indices' in params.aux_container:
                active_idx = params.aux_container['tir_active_class_indices']
                if active_idx is not None and class_stats['class_mean'].shape[0] != len(active_idx):
                    class_stats = {
                        'class_mean': class_stats['class_mean'][active_idx],
                        'class_cov_diag': class_stats['class_cov_diag'][active_idx],
                        'shared_cov_diag': class_stats['shared_cov_diag'],
                        'epsilon': class_stats['epsilon'],
                        'cov_type': class_stats['cov_type'],
                    }
            if class_stats is None:
                # Fallback: behave like cosine margin.
                all_sim_sorted, _ = similarity.sort(dim=2, descending=True)
                max_sim = all_sim_sorted[:, :, 0]
                neg_sim = all_sim_sorted[:, :, 1]
                raw_margin = max_sim - neg_sim
                margin_scores = raw_margin / self.temperature
                m = margin_scores.float()
                if self.weight_map == 'sigmoid':
                    w = 1 + self.beta * (1 - 2 * torch.sigmoid((m - self.alpha) / self.temperature))
                elif self.weight_map == 'softplus':
                    sp_a = F.softplus(torch.tensor(self.alpha, dtype=torch.float32, device=m.device))
                    raw = sp_a - F.softplus(m)
                    w = 1 + self.beta * raw / (sp_a + 1e-8)
                elif self.weight_map == 'relu_norm':
                    raw = F.relu(self.alpha - m)
                    w = 1 + self.beta * raw / (raw.max() + 1e-8)
                elif self.weight_map == 'exp_norm':
                    raw = torch.exp(-(m - self.alpha) / self.temperature)
                    w = 1 + self.beta * raw / (raw.mean() + 1e-8)
                else:
                    weights = torch.ones(B, M, dtype=m.dtype, device=visual_tokens.device)
                    mask = m > 0
                    if self.inhibit and self.enhance:
                        weights[mask] = 1 - self.beta * (m[mask] - self.alpha)
                    elif self.inhibit and not self.enhance:
                        weights[mask] = 1 - self.beta * m[mask]
                    elif not self.inhibit and self.enhance:
                        weights = torch.where(mask,
                                              1 + self.beta * (self.alpha - m),
                                              torch.ones_like(m))
                    else:
                        weights = torch.ones_like(m)
                    w = weights
                margin_scores = raw_margin
            else:
                mu_c = class_stats['class_mean']           # [K, D]
                var_c = class_stats['class_cov_diag']      # [K, D]
                eps = class_stats.get('epsilon', 1e-4)
                K = mu_c.shape[0]

                # Use the existing cosine similarity to pick c1/c2 (same as `margin`).
                # The score formula changes — distance becomes Mahalanobis instead of cosine.
                proj_norm = F.normalize(projected, dim=-1)             # [B, M, D]
                # top-1, top-2 class index per patch
                top1_cls = similarity.argmax(dim=-1)                   # [B, M]
                # runner-up: mask out top-1 and take argmax
                mask_top1 = F.one_hot(top1_cls, K).bool()              # [B, M, K]
                sim_masked = similarity.masked_fill(mask_top1, -1e4)
                top2_cls = sim_masked.argmax(dim=-1)                   # [B, M]

                # Gather per-patch (μ_{c1}, μ_{c2}) and (Σ_{c1}, Σ_{c2}) vectors.
                mu_y = torch.gather(mu_c.unsqueeze(0).expand(B, -1, -1), 1,
                                    top1_cls.unsqueeze(-1).expand(-1, -1, mu_c.shape[-1]))
                mu_h = torch.gather(mu_c.unsqueeze(0).expand(B, -1, -1), 1,
                                    top2_cls.unsqueeze(-1).expand(-1, -1, mu_c.shape[-1]))
                inv_y = 1.0 / (torch.gather(var_c.unsqueeze(0).expand(B, -1, -1), 1,
                                            top1_cls.unsqueeze(-1).expand(-1, -1, var_c.shape[-1])) + eps)
                inv_h = 1.0 / (torch.gather(var_c.unsqueeze(0).expand(B, -1, -1), 1,
                                            top2_cls.unsqueeze(-1).expand(-1, -1, var_c.shape[-1])) + eps)

                # Use the actual visual tokens (NOT projected) for the Mahalanobis distance.
                # This matches the diagonal-cov assumption on the pre-projection patch features.
                # For "in projection space" version, replace below with `projected`.
                z = visual_tokens.float()                            # [B, M, D_v]
                diff_y = z - mu_y
                diff_h = z - mu_h
                D_y = (diff_y * diff_y * inv_y).sum(dim=-1)          # [B, M]
                D_h = (diff_h * diff_h * inv_h).sum(dim=-1)          # [B, M]
                margin_scores = (D_h - D_y)                          # [B, M] — larger = patch belongs to c1
                m = (margin_scores / self.temperature).float()

                # Reuse the SAME softplus / sigmoid / linear weight_map as cosine-margin mode.
                if self.weight_map == 'sigmoid':
                    w = 1 + self.beta * (1 - 2 * torch.sigmoid((m - self.alpha) / self.temperature))
                elif self.weight_map == 'softplus':
                    sp_a = F.softplus(torch.tensor(self.alpha, dtype=torch.float32, device=m.device))
                    raw = sp_a - F.softplus(m)
                    w = 1 + self.beta * raw / (sp_a + 1e-8)
                elif self.weight_map == 'relu_norm':
                    raw = F.relu(self.alpha - m)
                    w = 1 + self.beta * raw / (raw.max() + 1e-8)
                elif self.weight_map == 'exp_norm':
                    raw = torch.exp(-(m - self.alpha) / self.temperature)
                    w = 1 + self.beta * raw / (raw.mean() + 1e-8)
                else:
                    weights = torch.ones(B, M, dtype=m.dtype, device=visual_tokens.device)
                    mask = m > 0
                    if self.inhibit and self.enhance:
                        weights[mask] = 1 - self.beta * (m[mask] - self.alpha)
                    elif self.inhibit and not self.enhance:
                        weights[mask] = 1 - self.beta * m[mask]
                    elif not self.inhibit and self.enhance:
                        weights = torch.where(mask,
                                              1 + self.beta * (self.alpha - m),
                                              torch.ones_like(m))
                    else:
                        weights = torch.ones_like(m)
                    w = weights

            weights = w.to(margin_scores.dtype)

        elif self.score_mode in ('margin_fisher_calib', 'margin_fisher_add'):
            # Fisher directional margin: per class-pair (a, b) scalar
            #   M_ab = ||mu_a - mu_b|| / sqrt(u^T (Sigma_a + Sigma_b) u + eps)
            # where u = (mu_a - mu_b) / ||mu_a - mu_b||.
            # This scalar M_ab is then used to CALIBRATE the cosine margin m_cos:
            #   S3 (margin_fisher_calib): m_final = m_cos * g(M_ab)
            #   S4 (margin_fisher_add):   m_final = (1 - alpha) m_cos + alpha zscore(M_ab)
            #
            # Requires class_stats in params.aux_container (same as margin_mahalanobis).
            # Falls back to plain cosine margin if class_stats is missing.

            class_stats = params.aux_container.get('tir_class_stats', None) if (params is not None and hasattr(params, 'aux_container')) else None
            if class_stats is not None and 'tir_active_class_indices' in params.aux_container:
                active_idx = params.aux_container['tir_active_class_indices']
                if active_idx is not None and class_stats['class_mean'].shape[0] != len(active_idx):
                    class_stats = {
                        'class_mean': class_stats['class_mean'][active_idx],
                        'class_cov_diag': class_stats['class_cov_diag'][active_idx],
                        'shared_cov_diag': class_stats['shared_cov_diag'],
                        'epsilon': class_stats['epsilon'],
                        'cov_type': class_stats['cov_type'],
                    }

            # top-1/top-2 class index per patch (same as the 'margin' mode)
            top1_cls = similarity.argmax(dim=-1)                   # [B, M]
            mask_top1 = F.one_hot(top1_cls, K).bool()              # [B, M, K]
            sim_masked = similarity.masked_fill(mask_top1, -1e4)
            top2_cls = sim_masked.argmax(dim=-1)                   # [B, M]

            # Plain cosine margin (m_cos)
            s1 = torch.gather(similarity, 2, top1_cls.unsqueeze(-1)).squeeze(-1)
            s2 = torch.gather(similarity, 2, top2_cls.unsqueeze(-1)).squeeze(-1)
            raw_margin = s1 - s2
            margin_scores = raw_margin / self.temperature
            m = margin_scores.float()

            if class_stats is None:
                # Fallback: pure cosine margin, no Fisher
                pass
            else:
                mu_c = class_stats['class_mean']                    # [K, D]
                var_c = class_stats['class_cov_diag']               # [K, D]
                eps = class_stats.get('epsilon', 1e-4)
                K_local = mu_c.shape[0]

                # Compute M_ab on the pre-projection patch feature space
                # (mu_c, var_c are from trainer's compute_oracle_class_stats_*,
                #  which operates in the TIR pre-projection visual_dim=768 space).
                mu_c_f = mu_c.float()
                var_c_f = var_c.float()
                diff = mu_c_f.unsqueeze(0) - mu_c_f.unsqueeze(1)    # [K, K, D]
                dist_norm = torch.norm(diff, dim=-1)                # [K, K]
                u = diff / (dist_norm.unsqueeze(-1) + 1e-6)
                v_ab = (u ** 2 * (var_c_f.unsqueeze(0) + var_c_f.unsqueeze(1))).sum(dim=-1)  # [K, K]
                M_ab = (dist_norm / torch.sqrt(v_ab + 1e-6)).clamp(min=0.0, max=10.0)  # [K, K]

                # Gather M_ab per patch position
                M_per_patch = M_ab[top1_cls, top2_cls]              # [B, M]
                M_per_patch = M_per_patch.float()

                if self.score_mode == 'margin_fisher_calib':
                    # Multiplicative calibration: m_final = m_cos * g(M_ab)
                    M0 = self.fisher_M0
                    tau_M = self.fisher_tau_M
                    sp_a = F.softplus(torch.tensor(M0 / tau_M, dtype=torch.float32,
                                                    device=M_per_patch.device))
                    sp_m = F.softplus((M_per_patch - M0) / tau_M)
                    g_M = sp_m / (sp_a + 1e-8)                     # (0, ~1+small]
                    margin_scores = (raw_margin * g_M) / self.temperature
                    m = margin_scores.float()
                else:  # 'margin_fisher_add'
                    # Linear fusion with episode-internal z-score
                    alpha = self.fisher_alpha
                    M_mu = M_per_patch.mean()
                    M_sd = M_per_patch.std()
                    if M_sd < 1e-12:
                        M_z = torch.zeros_like(M_per_patch)
                    else:
                        M_z = (M_per_patch - M_mu) / M_sd
                    margin_scores = ((1.0 - alpha) * raw_margin + alpha * M_z) / self.temperature
                    m = margin_scores.float()

            # Reuse the same weight_map logic as 'margin' mode
            if self.weight_map == 'sigmoid':
                w = 1 + self.beta * (1 - 2 * torch.sigmoid((m - self.alpha) / self.temperature))
            elif self.weight_map == 'softplus':
                sp_a = F.softplus(torch.tensor(self.alpha, dtype=torch.float32, device=m.device))
                raw = sp_a - F.softplus(m)
                w = 1 + self.beta * raw / (sp_a + 1e-8)
            elif self.weight_map == 'relu_norm':
                raw = F.relu(self.alpha - m)
                w = 1 + self.beta * raw / (raw.max() + 1e-8)
            elif self.weight_map == 'exp_norm':
                raw = torch.exp(-(m - self.alpha) / self.temperature)
                w = 1 + self.beta * raw / (raw.mean() + 1e-8)
            else:
                weights = torch.ones(B, M, dtype=m.dtype, device=visual_tokens.device)
                mask = m > 0
                if self.inhibit and self.enhance:
                    weights[mask] = 1 - self.beta * (m[mask] - self.alpha)
                elif self.inhibit and not self.enhance:
                    weights[mask] = 1 - self.beta * m[mask]
                elif not self.inhibit and self.enhance:
                    weights = torch.where(mask,
                                          1 + self.beta * (self.alpha - m),
                                          torch.ones_like(m))
                else:
                    weights = torch.ones_like(m)
                w = weights

            weights = w.to(margin_scores.dtype)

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

        elif self.score_mode == 'margin_tier':
            all_sim_sorted, _ = similarity.sort(dim=2, descending=True)
            max_sim = all_sim_sorted[:, :, 0]
            if self.topk_neg_k > 1:
                topk_neg_sim = all_sim_sorted[:, :, 1:self.topk_neg_k+1]
                neg_sim = topk_neg_sim.mean(dim=2)
            else:
                neg_sim = all_sim_sorted[:, :, 1]
            margin_scores = (max_sim - neg_sim) / self.temperature

            margin_scores = margin_scores.float()
            weights = torch.ones(B, M, dtype=torch.float32, device=visual_tokens.device)

            high_thresh = torch.quantile(margin_scores, 1 - self.high_ratio, dim=1, keepdim=True)
            low_thresh = torch.quantile(margin_scores, self.low_ratio, dim=1, keepdim=True)

            high_mask = margin_scores >= high_thresh
            low_mask = margin_scores <= low_thresh
            mid_mask = ~(high_mask | low_mask)

            weights[high_mask] = 1 + self.beta * self.tier_scale
            weights[mid_mask] = 1.0
            weights[low_mask] = 1 - self.beta * self.tier_scale

        elif self.score_mode == 'competition':
            # Token competition graph: combine gap with K-class similarity structure
            # similarity: [B, M, K]
            s = similarity.float()

            # 1. single-point gap (max - 2nd)
            sorted_s, _ = s.sort(dim=2, descending=True)
            gap = sorted_s[:, :, 0] - sorted_s[:, :, 1]  # [B, M]

            # 2. structure metric on the K-class similarity distribution
            if self.competition_metric == 'dominant':
                # gap * concentration = gap * (max / sum)
                concentration = sorted_s[:, :, 0] / (sorted_s.sum(dim=2) + 1e-6)
                score = gap * concentration
            elif self.competition_metric == 'gini':
                # Gini coefficient of softmax distribution (simplified, K=5 stable)
                p = F.softmax(s, dim=2)
                K = s.shape[2]
                sorted_p, _ = p.sort(dim=2, descending=True)
                cum = sorted_p.cumsum(dim=2)
                gini = (K + 1 - 2 * cum.sum(dim=2) / (p.sum(dim=2) + 1e-6)) / K
                score = gap * gini
            elif self.competition_metric == 'entropy':
                # gap * (1 - normalized entropy)
                p = F.softmax(s, dim=2)
                K = s.shape[2]
                ent = -(p * (p + 1e-8).log()).sum(dim=2)  # [B, M]
                max_ent = torch.log(torch.tensor(float(K), device=s.device))
                concentration = 1 - ent / (max_ent + 1e-8)
                score = gap * concentration
            else:
                score = gap  # fallback to standard margin

            margin_scores = score / self.temperature
            m = margin_scores

            # 3. reuse existing weight_map logic
            if self.weight_map == 'sigmoid':
                w = 1 + self.beta * (1 - 2 * torch.sigmoid((m - self.alpha) / self.temperature))
            elif self.weight_map == 'softplus':
                sp_a = F.softplus(torch.tensor(self.alpha, dtype=torch.float32, device=m.device))
                raw = sp_a - F.softplus(m)
                w = 1 + self.beta * raw / (sp_a + 1e-8)
            elif self.weight_map == 'relu_norm':
                raw = F.relu(self.alpha - m)
                w = 1 + self.beta * raw / (raw.max() + 1e-8)
            elif self.weight_map == 'exp_norm':
                raw = torch.exp(-(m - self.alpha) / self.temperature)
                w = 1 + self.beta * raw / (raw.mean() + 1e-8)
            else:
                weights = torch.ones(B, M, dtype=m.dtype, device=visual_tokens.device)
                mask = m > 0
                if self.inhibit and self.enhance:
                    weights[mask] = 1 - self.beta * (m[mask] - self.alpha)
                elif self.inhibit and not self.enhance:
                    weights[mask] = 1 - self.beta * m[mask]
                elif not self.inhibit and self.enhance:
                    weights = torch.where(mask,
                                          1 + self.beta * (self.alpha - m),
                                          torch.ones_like(m))
                else:
                    weights = torch.ones_like(m)
                w = weights

            weights = w.to(margin_scores.dtype)

        elif self.score_mode == 'consistency':
            # Support-Query Consistency: per-position, pairwise cosine similarity
            # of the [K]-dim class-profile across all samples in the batch.
            # At test time the trainer batches support+query together so the
            # "consistency" signal truly spans both sides.
            s = similarity.float()  # [B, M, K]
            B, M, K = s.shape

            s_n = F.normalize(s, dim=-1)  # [B, M, K]
            s_n_perm = s_n.permute(1, 0, 2)  # [M, B, K]
            sim_matrix = torch.bmm(s_n_perm, s_n_perm.transpose(1, 2))  # [M, B, B]
            eye_mask = torch.eye(B, device=s.device, dtype=s.dtype).unsqueeze(0)  # [1, B, B]
            consistency = ((sim_matrix - eye_mask).sum(dim=(1, 2))) / (B * (B - 1))  # [M], range ~[-1/(B-1), 1]

            if self.consistency_mode == 'times_margin':
                s_avg = s.mean(dim=0)  # [M, K]
                sorted_s, _ = s_avg.sort(dim=-1, descending=True)
                margin = sorted_s[:, 0] - sorted_s[:, 1]  # [M]
                raw_score = consistency * margin
                alpha_eff = self.alpha
            else:
                raw_score = consistency
                alpha_eff = self.consistency_alpha  # default 0.5 for [0,1]-ish range

            margin_scores = raw_score.unsqueeze(0).expand(B, -1) / self.temperature
            m = margin_scores

            if self.weight_map == 'sigmoid':
                w = 1 + self.beta * (1 - 2 * torch.sigmoid((m - alpha_eff) / self.temperature))
            elif self.weight_map == 'softplus':
                sp_a = F.softplus(torch.tensor(alpha_eff, dtype=torch.float32, device=m.device))
                raw = sp_a - F.softplus(m)
                w = 1 + self.beta * raw / (sp_a + 1e-8)
            elif self.weight_map == 'relu_norm':
                raw = F.relu(alpha_eff - m)
                w = 1 + self.beta * raw / (raw.max() + 1e-8)
            elif self.weight_map == 'exp_norm':
                raw = torch.exp(-(m - alpha_eff) / self.temperature)
                w = 1 + self.beta * raw / (raw.mean() + 1e-8)
            else:
                weights = torch.ones(B, M, dtype=m.dtype, device=visual_tokens.device)
                mask = m > 0
                if self.inhibit and self.enhance:
                    weights[mask] = 1 - self.beta * (m[mask] - alpha_eff)
                elif self.inhibit and not self.enhance:
                    weights[mask] = 1 - self.beta * m[mask]
                elif not self.inhibit and self.enhance:
                    weights = torch.where(mask,
                                          1 + self.beta * (alpha_eff - m),
                                          torch.ones_like(m))
                else:
                    weights = torch.ones_like(m)
                w = weights

            weights = w.to(margin_scores.dtype)

        else:
            weights = torch.ones(B, M, dtype=torch.float32, device=visual_tokens.device)

        weights = torch.clamp(weights, min=0.0, max=2.0)

        recalibrated_features = weights.unsqueeze(-1) * visual_tokens
        return recalibrated_features


def compute_oracle_class_stats_from_support(support_patches, support_labels, n_way, n_shot,
                                             cov_type='diagonal', shrinkage_lambda=0.5, epsilon=1e-4):
    """
    Compute per-class mean and diagonal covariance from support patch tokens.

    Args:
        support_patches: [n_way * n_shot, M, D] — patch tokens in the TIR projection space
                         (D = visual_dim, the pre-projection patch feature dim, e.g. 768).
                         These are the visual_tokens passed to TIRModule.forward at the
                         TIR insertion layer.
        support_labels: [n_way * n_shot] — class indices (0..n_way-1) for each support image.
        n_way: number of classes.
        n_shot: support shots per class.
        cov_type: 'diagonal' | 'shrinkage' | 'shared'
        shrinkage_lambda: shrinkage intensity (only for cov_type='shrinkage')
        epsilon: regularization added to diagonal before inverse

    Returns:
        dict with:
            'class_mean':   [n_way, D]
            'class_cov_diag': [n_way, D]
            'shared_cov_diag': [D] (only if cov_type='shared')
            'epsilon': float
            'cov_type': str
    """
    d = support_patches.shape[-1]
    all_means = []
    all_diag_covs = []
    all_pooled = []

    for c in range(n_way):
        mask = support_labels == c
        class_patches = support_patches[mask]                    # [n_shot, M, D]
        flat = class_patches.reshape(-1, d).float()             # [n_shot * M, D]
        all_pooled.append(flat)
        all_means.append(flat.mean(dim=0))
        if flat.shape[0] < 2:
            # Fall back to a tiny jittered covariance to avoid NaN.
            flat = flat + 1e-3 * torch.randn_like(flat)
        all_diag_covs.append(flat.var(dim=0, unbiased=True))

    class_mean = torch.stack(all_means)                          # [n_way, D]
    class_cov_diag = torch.stack(all_diag_covs)                  # [n_way, D]
    shared_cov_diag = torch.cat(all_pooled, dim=0).var(dim=0, unbiased=True)  # [D]

    if cov_type == 'shrinkage':
        avg_var = class_cov_diag.mean(dim=-1, keepdim=True)      # [n_way, 1]
        class_cov_diag = (1 - shrinkage_lambda) * class_cov_diag + shrinkage_lambda * avg_var

    return {
        'class_mean': class_mean,
        'class_cov_diag': class_cov_diag,
        'shared_cov_diag': shared_cov_diag,
        'epsilon': epsilon,
        'cov_type': cov_type,
    }


def compute_oracle_class_stats_from_all_target_samples(
    model, dataset_json_path, params,
    tir_layer_idx=10, batch_size=64, num_workers=4,
    max_per_class=0, device='cuda',
):
    """
    Encode ALL labeled samples in the target-domain dataset and return per-class
    Oracle statistics (mean + diagonal covariance) in the TIR pre-projection space.

    This is the upper-bound oracle setting: it uses the entire labeled pool (e.g.
    novel.json with ~10k images on ISIC) to estimate per-class mean and covariance,
    including the test query samples. It validates the score formula in isolation
    from 5-shot covariance noise.

    Args:
        model: trainer model (must have .image_encoder.base_visual)
        dataset_json_path: path to novel.json (must have image_names + image_labels)
        params: Params object with aux_container (passed to encoder blocks)
        tir_layer_idx: which ViT block to extract patch tokens at (default 10)
        batch_size: encoding batch size
        num_workers: DataLoader workers
        max_per_class: if >0, randomly subsample to at most this many per class (default 0=unlimited)
        device: 'cuda' or 'cpu'

    Returns:
        dict: { 'class_mean': [K, D], 'class_cov_diag': [K, D], 'shared_cov_diag': [D],
                'epsilon': float, 'cov_type': 'diagonal', 'per_class_N': [K] }
    """
    from data.dataset import SimpleDataset
    from data.datamgr import TransformLoader
    from torch.utils.data import DataLoader, Subset
    import numpy as np

    with open(dataset_json_path) as f:
        meta = json.load(f)
    image_labels = meta['image_labels']
    n_total = len(image_labels)
    K = len(set(image_labels))

    # Build dataset
    transform = TransformLoader(224).get_composed_transform(aug=False)
    dataset = SimpleDataset(dataset_json_path, transform)

    # Optional per-class subsampling
    if max_per_class > 0:
        rng = np.random.RandomState(0)
        keep = []
        for c in range(K):
            idx_c = [i for i, l in enumerate(image_labels) if l == c]
            if len(idx_c) > max_per_class:
                idx_c = sorted(rng.choice(idx_c, max_per_class, replace=False).tolist())
            keep.extend(idx_c)
        keep = sorted(keep)
        dataset = Subset(dataset, keep)
        n_total = len(keep)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)

    # Encode all images
    base_visual = model.image_encoder.base_visual
    target_dtype = base_visual.conv1.weight.dtype
    all_patches = []
    all_labels = []
    model.eval()
    print(f'[Oracle-all] encoding {n_total} images through encoder up to layer {tir_layer_idx}...')
    with torch.no_grad(), torch.amp.autocast(device_type='cuda', dtype=torch.float16):
        for batch_idx, (imgs, labels) in enumerate(loader):
            imgs = imgs.to(device, non_blocking=True).to(target_dtype)
            x = base_visual.conv1(imgs)
            x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
            cls = base_visual.class_embedding.to(x.dtype) + torch.zeros(
                x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
            x = torch.cat([cls, x], dim=1)
            x = x + base_visual.positional_embedding.to(x.dtype)
            x = base_visual.ln_pre(x)
            x = x.permute(1, 0, 2)
            for i, block in enumerate(base_visual.transformer.resblocks):
                params.aux_container['visual_block_id'] = i
                x = block(x, is_visual=True, params=params)
                if i == tir_layer_idx:
                    break
            patches = x[1:, :, :].permute(1, 0, 2).float().cpu()   # [B, 196, D]
            all_patches.append(patches)
            all_labels.append(labels)
            if (batch_idx + 1) % 10 == 0:
                print(f'  [Oracle-all] batch {batch_idx+1}/{(n_total + batch_size - 1) // batch_size}')

    all_patches = torch.cat(all_patches, dim=0)         # [N_total, 196, D]
    all_labels = torch.cat(all_labels, dim=0)           # [N_total]
    print(f'[Oracle-all] encoded {all_patches.shape[0]} images, '
          f'patch dim = {all_patches.shape[-1]}')

    # Compute per-class stats using existing helper
    n_per_class = [(all_labels == c).sum().item() for c in range(K)]
    print(f'[Oracle-all] per-class N: {n_per_class}')

    # Pass max-per-class as the "n_shot" placeholder (it's only used to dimension things)
    stats = compute_oracle_class_stats_from_support(
        all_patches, all_labels, n_way=K, n_shot=max(n_per_class),
        cov_type='diagonal', shrinkage_lambda=0.0, epsilon=1e-4)
    # Move tensors to GPU for downstream TIR forward (avoid CPU/CUDA mismatch).
    stats['class_mean'] = stats['class_mean'].to(device)
    stats['class_cov_diag'] = stats['class_cov_diag'].to(device)
    stats['shared_cov_diag'] = stats['shared_cov_diag'].to(device)
    stats['per_class_N'] = n_per_class
    return stats


def extract_support_patches_at_tir_layer(model, support_images, support_labels, n_way, n_shot, params,
                                         tir_layer_idx=10):
    """
    Run the support set through the encoder UP TO a TIR layer and return the
    patch tokens at that layer, organized per class.

    Returns:
        support_patches: [n_way * n_shot, M, D_v] — patch tokens in the TIR pre-projection space
    """
    # Access the underlying CLIP visual encoder
    base_visual = model.image_encoder.base_visual
    # Match the trainer's dtype convention: cast support images to model dtype (fp16).
    support_images = support_images.to(base_visual.conv1.weight.dtype)
    x = base_visual.conv1(support_images)
    x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
    cls_token = base_visual.class_embedding.to(x.dtype) + torch.zeros(
        x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
    x = torch.cat([cls_token, x], dim=1)
    x = x + base_visual.positional_embedding.to(x.dtype)
    x = base_visual.ln_pre(x)
    x = x.permute(1, 0, 2)                                       # [M+1, B, D]

    for i, block in enumerate(base_visual.transformer.resblocks):
        params.aux_container['visual_block_id'] = i
        x = block(x, is_visual=True, params=params)
        if i == tir_layer_idx:
            break

    # x is [M+1, B, D] — discard the CLS token (index 0), keep the M patch tokens.
    patch_tokens = x[1:, :, :].permute(1, 0, 2)                 # [B, M, D]
    return patch_tokens


def compute_classwise_similarity_and_margin(visual_tokens, text_embeddings):
    """
    Compute class-conditioned similarity and margin.

    Args:
        visual_tokens: [B, M, D] patch tokens (EXCLUDE cls token)
        text_embeddings: [K, D] normalized text embeddings

    Returns:
        similarity: [B, M, K] cosine similarities per class
        classwise_margin: [B, M, K] class-conditioned margins
    """
    v_norm = F.normalize(visual_tokens, dim=-1)
    t_norm = F.normalize(text_embeddings, dim=-1)
    similarity = torch.matmul(v_norm, t_norm.transpose(-2, -1))

    sorted_sim, _ = similarity.sort(dim=-1, descending=True)
    pos_sim = sorted_sim[..., 0]
    neg_sim = sorted_sim[..., 1]
    classwise_margin = pos_sim - neg_sim

    return similarity, classwise_margin


def compute_classwise_weights(classwise_margin, temperature, alpha, beta):
    """
    Compute softplus-based class-conditioned weights.

    Args:
        classwise_margin: [B, M, K] class-conditioned margins
        temperature: margin temperature (from args.tir_temperature)
        alpha: margin threshold (from args.tir_alpha)
        beta: weight penalty strength (from args.tir_beta)

    Returns:
        weights: [B, M, K] class-conditioned weights
    """
    sp_a = F.softplus(torch.tensor(alpha, dtype=torch.float32, device=classwise_margin.device))
    margin_scores = classwise_margin / temperature
    raw = sp_a - F.softplus(margin_scores)
    weights = 1 + beta * raw / (sp_a + 1e-8)
    weights = torch.clamp(weights, min=0.0, max=2.0)
    return weights


def compute_label_conditioned_margin(similarity, labels):
    """
    Compute label-conditioned margin for Diagnostic 2.

    Args:
        similarity: [B, M, K] cosine similarities
        labels: [B] ground truth class indices

    Returns:
        label_margin: [B, M] per-token margin for true class
    """
    B, M, K = similarity.shape
    label_sim = similarity.gather(dim=2, index=labels.unsqueeze(-1).expand(B, M, 1)).squeeze(-1)

    masked_sim = similarity.clone()
    batch_idx = torch.arange(B, device=similarity.device).unsqueeze(1).expand(B, M)
    token_idx = torch.arange(M, device=similarity.device).unsqueeze(0).expand(B, M)
    masked_sim[batch_idx, token_idx, labels.unsqueeze(1).expand(B, M)] = -1e4
    best_wrong_sim = masked_sim.max(dim=2).values

    label_margin = label_sim - best_wrong_sim
    return label_margin


def aggregate_patch_to_class_topk(patch_logits, weights, token_topk=10):
    """
    Aggregate patch-level to class-level using top-k weighted mean.

    Args:
        patch_logits: [B, M, K] similarity scores
        weights: [B, M, K] class-conditioned weights
        token_topk: number of top tokens to average

    Returns:
        class_scores: [B, K] aggregated scores
        class_preds: [B] predictions
    """
    B, M, K = patch_logits.shape
    weighted = weights * patch_logits

    topk_vals, _ = torch.topk(weighted, min(token_topk, M), dim=1)
    class_scores = topk_vals.mean(dim=1)
    class_preds = class_scores.argmax(dim=-1)

    return class_scores, class_preds


def aggregate_patch_to_class_mean(patch_logits, weights):
    """
    Aggregate patch-level to class-level using mean (for comparison).

    Args:
        patch_logits: [B, M, K] similarity scores
        weights: [B, M, K] class-conditioned weights

    Returns:
        class_scores: [B, K] aggregated scores
        class_preds: [B] predictions
    """
    weighted = weights * patch_logits
    class_scores = weighted.mean(dim=1)
    class_preds = class_scores.argmax(dim=-1)
    return class_scores, class_preds


def compute_margin_statistics(margins):
    """
    Compute margin distribution statistics.

    Args:
        margins: [N, M] per-token margins

    Returns:
        dict with mean, std, median, p25, p75, positive_ratio, negative_ratio
    """
    flat = margins.flatten().float().cpu().numpy()
    return {
        'margin_mean': float(np.mean(flat)),
        'margin_std': float(np.std(flat)),
        'margin_median': float(np.median(flat)),
        'margin_p25': float(np.percentile(flat, 25)),
        'margin_p75': float(np.percentile(flat, 75)),
        'positive_margin_ratio': float(np.mean(flat > 0)),
        'negative_margin_ratio': float(np.mean(flat < 0)),
        'top10_margin_mean': float(np.mean(np.sort(flat)[-10:])),
        'bottom10_margin_mean': float(np.mean(np.sort(flat)[:10])),
    }


class TIRVisionTransformer(nn.Module):
    """
    Vision Transformer with TIR inserted at specified layers
    """
    def __init__(self, base_visual, tir_layers=[8, 10], visual_dim=768, text_dim=512, alpha=3.0, beta=0.5, topk_ratio=0.3,
                 inhibit=True, enhance=True, score_mode='sum', temperature=1.0, topk_neg_k=1,
                 high_ratio=0.33, low_ratio=0.33, tier_scale=1.0, weight_map='linear',
                 competition_metric='dominant', consistency_mode='alone', consistency_alpha=0.5,
                 fisher_M0=1.5, fisher_tau_M=0.5, fisher_alpha=0.3):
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
                topk_neg_k=topk_neg_k,
                high_ratio=high_ratio,
                low_ratio=low_ratio,
                tier_scale=tier_scale,
                weight_map=weight_map,
                competition_metric=competition_metric,
                consistency_mode=consistency_mode,
                consistency_alpha=consistency_alpha,
                fisher_M0=fisher_M0,
                fisher_tau_M=fisher_tau_M,
                fisher_alpha=fisher_alpha,
            )
        self.visual_dim = visual_dim
        self.text_dim = text_dim

        # Replace each TIRModule's random-init proj with CLIP's pre-trained visual.proj,
        # AND swap its random-init LayerNorm for CLIP's ln_post.
        # Paper Eq.2 says V' = LayerNorm(V) W_p where W_p is CLIP's visual-text projection
        # matrix. In CLIP, ln_post + visual.proj is the canonical pre-projection norm pair
        # (the baseline forward uses this pair on the final CLS token at line 1020-1023).
        # The default nn.LayerNorm(768) inside TIRModule is uninitialized noise — replacing
        # it with the trained ln_post preserves CLIP's representation geometry.
        #
        # Critical: both ln_post and visual.proj are CLIP's pre-trained weights and MUST stay
        # frozen. Paper §3 only learns the scalar weight w from data; the projection geometry
        # is fixed. Without `requires_grad=False`, the trainer's optimizer
        # (`lora_params + tir_params` at line 1628) would update these CLIP weights at
        # lr=2e-4 and corrupt the pre-trained feature space within 100 epochs.
        clip_vp = getattr(base_visual, 'proj', None)
        clip_ln_post = getattr(base_visual, 'ln_post', None)
        if clip_vp is not None:
            for m in self.tir_modules.values():
                with torch.no_grad():
                    m.proj.weight.copy_(clip_vp.data.t())
                    if m.proj.bias is not None:
                        m.proj.bias.zero_()
                if clip_ln_post is not None:
                    m.ln = clip_ln_post
                # Freeze the CLIP-borrowed weights. The whole TIRModule is non-parametric
                # by paper design (Eq.6 derives w from frozen similarity).
                m.proj.weight.requires_grad = False
                if m.proj.bias is not None:
                    m.proj.bias.requires_grad = False
                for p in m.ln.parameters():
                    p.requires_grad = False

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
                visual_tokens = x[1:, :, :].permute(1, 0, 2).contiguous()
                if params.aux_container.get('run_diagnostics', False):
                    params.aux_container[f'pre_tir_patch_layer_{i}'] = visual_tokens.clone()
                    params.aux_container[f'pre_tir_cls_layer_{i}'] = cls_token.clone()
                recalibrated = self.tir_modules[str(i)](visual_tokens, text_embeddings, params=params)
                if params.aux_container.get('run_diagnostics', False):
                    params.aux_container[f'post_tir_patch_layer_{i}'] = recalibrated.clone()
                    params.aux_container[f'post_tir_cls_layer_{i}'] = cls_token.clone()
                x = torch.cat([cls_token, recalibrated.permute(1, 0, 2)], dim=0)

        x = x.permute(1, 0, 2)
        x = self.base_visual.ln_post(x[:, 0, :])
        if self.base_visual.proj is not None:
            x = x @ self.base_visual.proj

        return x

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
        self.image_encoder = TIRVisionTransformer(
            clip_model.visual,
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
            topk_neg_k=args.tir_topk_neg_k if hasattr(args, 'tir_topk_neg_k') else 1,
            high_ratio=args.tir_high_ratio if hasattr(args, 'tir_high_ratio') else 0.33,
            low_ratio=args.tir_low_ratio if hasattr(args, 'tir_low_ratio') else 0.33,
            tier_scale=args.tir_tier_scale if hasattr(args, 'tir_tier_scale') else 1.0,
            weight_map=args.tir_weight_map if hasattr(args, 'tir_weight_map') else 'linear',
            competition_metric=args.tir_competition_metric if hasattr(args, 'tir_competition_metric') else 'dominant',
            consistency_mode=args.tir_consistency_mode if hasattr(args, 'tir_consistency_mode') else 'alone',
            consistency_alpha=args.tir_consistency_alpha if hasattr(args, 'tir_consistency_alpha') else 0.5,
            fisher_M0=args.fisher_M0 if hasattr(args, 'fisher_M0') else 1.5,
            fisher_tau_M=args.fisher_tau_M if hasattr(args, 'fisher_tau_M') else 0.5,
            fisher_alpha=args.fisher_alpha if hasattr(args, 'fisher_alpha') else 0.3,
        )
        self.text_encoder = TextEncoder(clip_model, params)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype

        #ids = [0, 1]#, 10, 9, 8, 7]
        #self.cross_w = nn.Parameter(F.one_hot(torch.tensor(11), 12).to(self.dtype) + torch.randn(12).to(self.dtype) * 0.00001) # [num_block]
        #self.cross_w = nn.Parameter(torch.zeros(11).to(self.dtype)) # [num_block]
        #self.cross_w = nn.Parameter(F.one_hot(torch.tensor(ids), 12).to(self.dtype).sum(0)) # [num_block]


    def forward(self, image, label=None, params=None, sp_img=None):
        # image_features: [b, c]; text_features: [num_class, c]; label: [b]
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            prompts = self.prompt_learner()
            tokenized_prompts = self.tokenized_prompts
            text_features = self.text_encoder(prompts, tokenized_prompts, params=params) # [num_block, num_class, c]
            params.aux_container['txt_feat'] = text_features #8
            #params.aux_container['txt_feat'] = params.aux_container['txt_block_feats'][int(params.aux_param2)] # 0-11, 11 is text_feature


            #params.aux_container['txt_feat'] = params.aux_container['txt_block_feats'][7] # 0-11, 11 is text_feature

            # image_features = self.image_encoder(image.type(self.dtype))
            image_features = self.image_encoder(image, text_embeddings=text_features, params=params)
            params.aux_container['img_feat'] = image_features  # for diagnostic probe


            if sp_img is not None:
                sp_img_feats = self.image_encoder(sp_img, text_embeddings=text_features, params=params) # [B, c]
                if params.aug:
                    sp_img_feats = sp_img_feats.reshape([-1, params.test_n_way, params.n_shot, sp_img_feats.shape[-1]])
                    sp_img_feats = sp_img_feats.mean(dim=[0,2]) # [cps, c]
                else:
                    sp_img_feats = sp_img_feats.reshape([params.test_n_way, params.n_shot, sp_img_feats.shape[-1]])
                    sp_img_feats = sp_img_feats.mean(dim=1) # [cps, c]
                sp_img_feats = F.normalize(sp_img_feats, dim=-1).half()


        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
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
        if getattr(params, 'logit_scale', None) is not None:
            logit_scale = params.logit_scale
        else:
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


def finetune(args, dataset):
    current_time = datetime.now()

    time_str = current_time.strftime("%Y-%m-%d %H:%M:%S")
    out_file = 'output/log/'+dataset + '/tir_coop_lora/'
    if os.path.exists(out_file):
        out_file = out_file + time_str+'.txt'
        out = open(out_file, 'a')
    else:
        os.makedirs('output/log/'+dataset + '/tir_coop_lora')
        out_file = out_file + time_str+'.txt'
        out = open(out_file, 'a')

    
    n_way = args.test_n_way
    n_support = args.n_shot
    n_query = 15

    total_num = 0
    iter_num = 800 if args.n_shot == 1 else 400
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
        # Store the original (7-way) class indices for this 5-way episode. Used by margin_mahalanobis
        # to slice full-pool Oracle stats down to just the 5 active classes.
        params.aux_container['tir_active_class_indices'] = list(idxs)

        clip_model = load_clip_to_cpu(args)
        list_lora_layers = apply_lora(args, clip_model)
        tir_coop_lora_model = CustomCLIP(args, batch_classnames, clip_model, params)

        #### load source-domain-trained model ####
        if params.ckp_path is not None:
            pre_model_state_dict = torch.load(params.ckp_path)
            model_state_dict = tir_coop_lora_model.state_dict()
            number = 0
            for name in pre_model_state_dict['state'].keys():
                if name in model_state_dict.keys() and "prompt_learner.token_" not in name:# and "lora" not in name:
                    number += 1
                    model_state_dict[name] = pre_model_state_dict['state'][name]
            tir_coop_lora_model.load_state_dict(model_state_dict)
        ##########################################

        for name, param in tir_coop_lora_model.named_parameters():
            # param = param.to(torch.float32)
            param = param.type(torch.float16)

        for name, param in tir_coop_lora_model.named_parameters():
            
            if "prompt_learner" not in name and "lora" not in name and "txt_w" not in name and "vpt" not in name and 'txt2visual_proj' not in name and 'ln_1_pos' not in name and 'pos_rate' not in name :
                #print('nograd:',name)
                param.requires_grad_(False)
            #else:
                #print('grad:',name)
       #exit()
        total_epoch = args.total_epoch
        batch_size = 9999 # use all support samples in each step

        lora_params = get_lora_parameters(tir_coop_lora_model)
        coop_params=[]
        other_params=[]
        tir_params = []
        for name, param in tir_coop_lora_model.named_parameters():
            if "prompt_learner" in name:
                coop_params.append(param)
            elif "lora" in name:
                pass
            elif "tir" in name:
                tir_params.append(param)
            else:
                other_params.append(param)
                

        lora_optimizer = torch.optim.AdamW(#[
                                    #   {'params':visual_params, 'lr':2e-4},
                                    #    {'params':text_params, 'lr':0.2}
                                    #],
                                    lora_params + tir_params, lr=args.lora_lr,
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
    
        tir_coop_lora_model = tir_coop_lora_model.cuda()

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
        
        epoch_loss = []
        tir_coop_lora_model.train()
        for epoch in range(total_epoch):
            rand_id = np.random.permutation(support_size)

            for j in range(0, support_size, batch_size):
                coop_optimizer.zero_grad()
                lora_optimizer.zero_grad()
                other_optimizer.zero_grad()

                selected_id = torch.from_numpy(rand_id[j: min(j+batch_size, support_size)]).cuda()

                z_batch = x_a_i[selected_id]
                y_batch = y_a_i[selected_id]  # support label
                params.aux_container['label'] = y_batch
                #print(y_batch.shape)
                #exit()

                # logits = forward(args, model, batch_classnames, z_batch)
                logits = tir_coop_lora_model(z_batch, params=params)#, sp_img=x_a_i)
                loss = F.cross_entropy(logits, y_batch)
                # print(loss)

                #token_logits = params.aux_container['token_logits']
                #token_loss = F.cross_entropy(token_logits, y_batch)
                #loss = loss + token_loss * params.aux_param2


                epoch_loss.append(loss.cpu().detach().numpy())
                loss.backward()
                #print(tir_coop_lora_model.text_encoder.alphas.grad); exit()
                coop_optimizer.step()
                lora_optimizer.step()
                other_optimizer.step()

        # if args.save_lora:
        #     save_lora(args, list_lora_layers)
        tir_coop_lora_model.eval()

        # [0,0,0,....,1,1,1,......4,4,4,...]
        y_query = np.repeat(range(n_way), n_query)
        params.aux_container['label'] = torch.tensor(y_query).cuda()

#print(F.softplus(tir_coop_lora_model.text_encoder.alphas) / F.softplus(tir_coop_lora_model.text_encoder.alphas).sum()); exit()

        # === Pre-compute Oracle class stats for margin_mahalanobis / fisher modes ===
        if args.score_mode in ('margin_mahalanobis', 'margin_fisher_calib', 'margin_fisher_add'):
            use_all = getattr(args, 'tir_oracle_use_all_samples', False)
            cache_key = 'tir_oracle_all_stats_cached'
            if use_all and cache_key in params.aux_container:
                # Cached: reuse across episodes.
                params.aux_container['tir_class_stats'] = params.aux_container[cache_key]
            elif use_all:
                # One-time offline encoding of the full labeled target-domain pool.
                try:
                    pool_path = os.path.join(args.data_path, args.dataset, 'novel.json')
                    print(f'[Oracle-all] encoding full pool from {pool_path}...')
                    oracle_stats = compute_oracle_class_stats_from_all_target_samples(
                        tir_coop_lora_model, pool_path, params,
                        tir_layer_idx=getattr(args, 'tir_oracle_layer', 10),
                        batch_size=64, num_workers=4,
                        max_per_class=getattr(args, 'tir_oracle_pool_max_per_class', 0),
                        device='cuda')
                    print(f'[Oracle-all] stats ready: class_mean {tuple(oracle_stats["class_mean"].shape)}, '
                          f'class_cov_diag {tuple(oracle_stats["class_cov_diag"].shape)}, '
                          f'per_class_N={oracle_stats["per_class_N"]}')
                    params.aux_container[cache_key] = oracle_stats
                    params.aux_container['tir_class_stats'] = oracle_stats
                except Exception as e:
                    print(f'[Oracle-all] encoding failed: {e}')
                    import traceback; traceback.print_exc()
                    params.aux_container.pop('tir_class_stats', None)
            else:
                # Per-episode 5-shot encoding (original behavior).
                try:
                    with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                        support_labels_ep = torch.arange(n_way, device='cuda').repeat_interleave(n_support)
                        sup_patches = extract_support_patches_at_tir_layer(
                            tir_coop_lora_model, x_a_i.cuda(), support_labels_ep,
                            n_way, n_support, params,
                            tir_layer_idx=getattr(args, 'tir_oracle_layer', 10))
                        oracle_stats = compute_oracle_class_stats_from_support(
                            sup_patches, support_labels_ep, n_way, n_support,
                            cov_type=getattr(args, 'tir_oracle_cov_type', 'diagonal'),
                            shrinkage_lambda=getattr(args, 'tir_oracle_shrinkage_lambda', 0.5),
                            epsilon=getattr(args, 'tir_oracle_epsilon', 1e-4))
                        params.aux_container['tir_class_stats'] = oracle_stats
                except Exception as e:
                    print(f'[Oracle stats] failed: {e}')
                    import traceback; traceback.print_exc()
                    params.aux_container.pop('tir_class_stats', None)
        else:
            params.aux_container.pop('tir_class_stats', None)

        output = tir_coop_lora_model(x_b_i.cuda(), params=params)#, sp_img=x_a_i.cuda())
        if args.score_mode == 'consistency':
            n_sup = x_a_i.shape[0]
            combined = torch.cat([x_a_i, x_b_i], dim=0).cuda()
            output_all = tir_coop_lora_model(combined, params=params)
            output = output_all[n_sup:]
            # keep img_feat as query-only for the probe
            params.aux_container['img_feat'] = params.aux_container['img_feat'][n_sup:]

        # output = evaluate(args, model, batch_classnames, x_b_i.cuda())
        topk_scores, topk_labels = output.data.topk(1, 1, True, True)
        topk_ind = topk_labels.cpu().numpy()
        
        log_str = dataset + ' iteration %d/%d :'%(i, iter_num)

        top1_correct = np.sum(topk_ind[:,0] == y_query)
        correct_this, count_this = float(top1_correct), len(y_query)
        acc_all.append((correct_this/ count_this *100))
        
        acc_all_np = np.asarray(acc_all); acc_mean = np.mean(acc_all_np); acc_std = np.std(acc_all_np)
        log_str = log_str + ' Query Acc = %4.2f, Avg Acc = %4.2f%% +- %4.2f%%'%(correct_this/ count_this *100, acc_mean, 1.96 * acc_std/np.sqrt(total_num+1))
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

    # --- diagnostic probe (txt_margin / proto_margin / flip_rate) ---
    if getattr(args, 'tir_probe', 0) == 1:
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            tir_coop_lora_model.eval()
            text_feats = params.aux_container['txt_feat']  # [K, D]
            text_feats = F.normalize(text_feats.float(), dim=-1)

            # query image features (use saved features, not logits)
            qry_feats = params.aux_container['img_feat'].float()  # [Q, D]
            qry_feats_n = F.normalize(qry_feats, dim=-1)
            sim_txt = qry_feats_n @ text_feats.t()  # [Q, K]
            Q = sim_txt.size(0)
            gt_idx = np.array(y_query)
            gt_idx_t = torch.tensor(gt_idx, device=sim_txt.device)
            correct_sim = sim_txt.gather(1, gt_idx_t.unsqueeze(1)).squeeze(1)
            sim_txt_masked = sim_txt.clone()
            sim_txt_masked[torch.arange(Q, device=sim_txt.device), gt_idx_t] = -1e4
            wrong_sim = sim_txt_masked.max(dim=1).values
            txt_margin = (correct_sim - wrong_sim).mean().item()

            # prototypes (mean of support image features per class)
            text_feats_orig = params.aux_container['txt_feat']  # fp16 original
            sup_feats = []
            params.aux_container['label'] = y_a_i
            params.aug = False
            for s_i in range(0, x_a_i.shape[0], 64):
                batch = x_a_i[s_i:s_i+64].cuda().half()  # match conv1 fp16
                f = tir_coop_lora_model.image_encoder(batch, text_embeddings=text_feats_orig, params=params)
                sup_feats.append(f.float())
            sup_feats = torch.cat(sup_feats, dim=0)  # [N*K, D]
            sup_feats_n = F.normalize(sup_feats, dim=-1)
            labels = y_a_i[:sup_feats.size(0)].cpu().numpy() if torch.is_tensor(y_a_i) else np.asarray(y_a_i[:sup_feats.size(0)])
            proto_list = []
            for c in range(n_way):
                m = (labels == c)
                if m.sum() == 0:
                    proto_list.append(torch.zeros(text_feats.size(1), device=sup_feats_n.device))
                else:
                    proto_list.append(sup_feats_n[m].mean(dim=0))
            prototypes = F.normalize(torch.stack(proto_list, dim=0), dim=-1)  # [K, D]
            sim_proto = qry_feats_n @ prototypes.t()  # [Q, K]
            correct_sim_p = sim_proto.gather(1, gt_idx_t.unsqueeze(1)).squeeze(1)
            sim_proto_masked = sim_proto.clone()
            sim_proto_masked[torch.arange(Q, device=sim_proto.device), gt_idx_t] = -1e4
            wrong_sim_p = sim_proto_masked.max(dim=1).values
            proto_margin = (correct_sim_p - wrong_sim_p).mean().item()

            # flip_rate: resample support 8 times, re-evaluate, count prediction flips
            rng_state = torch.random.get_rng_state()
            n_flip_trials = 8
            orig_pred = sim_txt.argmax(dim=1)
            flips = 0
            per_class_indices = []
            for c in range(n_way):
                idx_c = np.where(labels == c)[0]
                per_class_indices.append(idx_c)
            for _ in range(n_flip_trials):
                sampled_feats = []
                for c in range(n_way):
                    idx_c = per_class_indices[c]
                    pick = idx_c[torch.randperm(len(idx_c), device='cpu')[:n_support]]
                    sampled_feats.append(sup_feats_n[pick].mean(dim=0))
                new_proto = F.normalize(torch.stack(sampled_feats, dim=0), dim=-1)
                new_sim = qry_feats_n @ new_proto.t()
                new_pred = new_sim.argmax(dim=1)
                flips += (new_pred != orig_pred).sum().item()
            torch.random.set_rng_state(rng_state)
            flip_rate = flips / (Q * n_flip_trials)

            log_str = dataset[:4] + ' Probe: txt_margin=%.4f proto_margin=%.4f flip_rate=%.4f' % (
                txt_margin, proto_margin, flip_rate)
            log(out, log_str)

    if getattr(args, 'run_diagnostics', 0) == 1:
        os.makedirs(args.diagnostic_save_dir, exist_ok=True)
        save_dir = args.diagnostic_save_dir

        log_str = f'{dataset[:4]} Running diagnostics...'
        log(out, log_str)

        diag_episode_results = []
        diag_margin_stats = {'pre_tir': {}, 'post_tir': {}}
        diag_bank_stats = []

        diag_iter = min(getattr(args, 'diagnostic_iterations', 20), iter_num)

        for diag_idx in range(diag_iter):
            data_loader_iter = iter(data_loader)
            for ep_idx in range(diag_idx + 1):
                x_diag, y_diag = next(data_loader_iter)

            if params.aug:
                x_diag_ep = x_diag[0].cuda()
                y_diag_np = np.array([row[0].item() for row in y_diag[0]])
            else:
                x_diag_ep = x_diag.cuda()
                y_diag_np = np.array([row[0].item() for row in y_diag])

            idxs_diag = y_diag_np.tolist()
            batch_classnames_diag = [label_names[idx] for idx in idxs_diag]

            clip_model_d = load_clip_to_cpu(args)
            list_lora_layers_d = apply_lora(args, clip_model_d)
            tir_model_d = CustomCLIP(args, batch_classnames_diag, clip_model_d, params)

            for name, param in tir_model_d.named_parameters():
                param.type(torch.float16)
            for name, param in tir_model_d.named_parameters():
                if "prompt_learner" not in name and "lora" not in name and "txt_w" not in name and "vpt" not in name and 'txt2visual_proj' not in name and 'ln_1_pos' not in name and 'pos_rate' not in name:
                    param.requires_grad_(False)

            tir_model_d = tir_model_d.cuda()
            tir_model_d.eval()

            params.aux_container['run_diagnostics'] = True

            n_query_d = x_diag_ep.size(1) - n_support
            x_var_d = Variable(x_diag_ep)
            y_a_i_d = Variable(torch.from_numpy(np.repeat(range(n_way), n_support))).cuda()
            x_b_i_d = x_var_d[:, n_support:, :, :, :].contiguous().view(n_way * n_query_d, *x_diag_ep.size()[2:])
            x_a_i_d = x_var_d[:, :n_support, :, :, :].contiguous().view(n_way * n_support, *x_diag_ep.size()[2:])
            y_query_d = np.repeat(range(n_way), n_query_d)

            text_feats_d = params.aux_container['txt_feat']
            text_feats_d_norm = F.normalize(text_feats_d.float(), dim=-1)

            output_d = tir_model_d(x_b_i_d.cuda(), params=params)
            cls_pred_d = output_d.argmax(dim=1).cpu().numpy()

            for layer_i in args.tir_layers:
                pre_key = f'pre_tir_patch_layer_{layer_i}'
                post_key = f'post_tir_patch_layer_{layer_i}'

                if pre_key in params.aux_container and post_key in params.aux_container:
                    pre_tokens = params.aux_container[pre_key].float()
                    post_tokens = params.aux_container[post_key].float()

                    pre_sim, _ = compute_classwise_similarity_and_margin(pre_tokens, text_feats_d_norm)
                    post_sim, _ = compute_classwise_similarity_and_margin(post_tokens, text_feats_d_norm)

                    pre_margin = compute_label_conditioned_margin(pre_sim, torch.tensor(y_query_d, device=pre_sim.device))
                    post_margin = compute_label_conditioned_margin(post_sim, torch.tensor(y_query_d, device=post_sim.device))

                    pre_weights = compute_classwise_weights(pre_sim.max(dim=-1).values.unsqueeze(-1).expand_as(pre_sim), args.tir_temperature, args.tir_alpha, args.tir_beta)
                    post_weights = compute_classwise_weights(post_sim.max(dim=-1).values.unsqueeze(-1).expand_as(post_sim), args.tir_temperature, args.tir_alpha, args.tir_beta)

                    _, patch_pred_pre = aggregate_patch_to_class_topk(pre_sim, pre_weights, getattr(args, 'diag1_token_topk', 10))
                    _, patch_pred_post = aggregate_patch_to_class_topk(post_sim, post_weights, getattr(args, 'diag1_token_topk', 10))
                    patch_pred_pre = patch_pred_pre.cpu().numpy()
                    patch_pred_post = patch_pred_post.cpu().numpy()

                    for q_idx in range(len(cls_pred_d)):
                        diag_episode_results.append({
                            'episode_id': diag_idx,
                            'query_id': q_idx,
                            'label': y_query_d[q_idx],
                            'cls_pred': int(cls_pred_d[q_idx]),
                            'patch_pred_pre_tir': int(patch_pred_pre[q_idx]),
                            'patch_pred_post_tir': int(patch_pred_post[q_idx]),
                            'layer': layer_i,
                        })

                    pre_margin_np = pre_margin.cpu().numpy()
                    post_margin_np = post_margin.cpu().numpy()

                    sup_end = n_way * n_support
                    qry_start = sup_end
                    qry_end = sup_end + n_way * n_query_d

                    pre_sup_margin = pre_margin_np[:sup_end].flatten()
                    pre_qry_margin = pre_margin_np[qry_start:qry_end].flatten()
                    post_sup_margin = post_margin_np[:sup_end].flatten()
                    post_qry_margin = post_margin_np[qry_start:qry_end].flatten()

                    layer_key = str(layer_i)
                    if layer_key not in diag_margin_stats['pre_tir']:
                        diag_margin_stats['pre_tir'][layer_key] = {'support': [], 'query': []}
                        diag_margin_stats['post_tir'][layer_key] = {'support': [], 'query': []}

                    diag_margin_stats['pre_tir'][layer_key]['support'].extend(pre_sup_margin.tolist())
                    diag_margin_stats['pre_tir'][layer_key]['query'].extend(pre_qry_margin.tolist())
                    diag_margin_stats['post_tir'][layer_key]['support'].extend(post_sup_margin.tolist())
                    diag_margin_stats['post_tir'][layer_key]['query'].extend(post_qry_margin.tolist())

                    raw_bank = build_support_bank(x_a_i_d, tir_model_d, params, text_feats_d_norm, n_way, n_support, purified=False)
                    purified_bank = build_support_bank(x_a_i_d, tir_model_d, params, text_feats_d_norm, n_way, n_support, purified=True)

                    raw_results = compute_query_bank_matching(x_b_i_d, tir_model_d, params, text_feats_d_norm, raw_bank, y_query_d, args)
                    purified_results = compute_query_bank_matching(x_b_i_d, tir_model_d, params, text_feats_d_norm, purified_bank, y_query_d, args)

                    for b_idx in range(len(cls_pred_d)):
                        diag_bank_stats.append({
                            'episode_id': diag_idx,
                            'query_id': b_idx,
                            'label': y_query_d[b_idx],
                            'cls_pred': int(cls_pred_d[b_idx]),
                            'raw_bank_pred': int(raw_results['bank_pred'][b_idx]),
                            'raw_bank_score_true': float(raw_results['bank_score_true'][b_idx]),
                            'raw_bank_score_cls_pred': float(raw_results['bank_score_cls_pred'][b_idx]),
                            'raw_bank_score_best_wrong': float(raw_results['bank_score_best_wrong'][b_idx]),
                            'purified_bank_pred': int(purified_results['bank_pred'][b_idx]),
                            'purified_bank_score_true': float(purified_results['bank_score_true'][b_idx]),
                            'purified_bank_score_cls_pred': float(purified_results['bank_score_cls_pred'][b_idx]),
                            'purified_bank_score_best_wrong': float(purified_results['bank_score_best_wrong'][b_idx]),
                        })

            params.aux_container['run_diagnostics'] = False
            del tir_model_d, clip_model_d
            torch.cuda.empty_cache()

        summary = compute_diagnostic_summary(
            diag_episode_results, diag_margin_stats, diag_bank_stats,
            dataset, args
        )

        with open(os.path.join(save_dir, f'diagnostic_summary_{dataset}.json'), 'w') as f:
            json.dump(summary, f, indent=2)

        if diag_episode_results:
            pd.DataFrame(diag_episode_results).to_csv(
                os.path.join(save_dir, f'cls_patch_complementarity_{dataset}.csv'), index=False
            )

        margin_rows = []
        for tir_type in ['pre_tir', 'post_tir']:
            for layer_key in diag_margin_stats[tir_type]:
                for split in ['support', 'query']:
                    margins = np.array(diag_margin_stats[tir_type][layer_key][split])
                    if len(margins) > 0:
                        margin_rows.append({
                            'dataset': dataset,
                            'tir_type': tir_type,
                            'layer': layer_key,
                            'split': split,
                            'margin_mean': float(np.mean(margins)),
                            'margin_std': float(np.std(margins)),
                            'margin_median': float(np.median(margins)),
                            'positive_margin_ratio': float(np.mean(margins > 0)),
                            'negative_margin_ratio': float(np.mean(margins < 0)),
                        })
        if margin_rows:
            pd.DataFrame(margin_rows).to_csv(
                os.path.join(save_dir, f'support_query_margin_stats_{dataset}.csv'), index=False
            )

        if diag_bank_stats:
            pd.DataFrame(diag_bank_stats).to_csv(
                os.path.join(save_dir, f'support_bank_matching_{dataset}.csv'), index=False
            )

        log_str = f'{dataset[:4]} Diagnostics complete. Summary: {summary.get("summary", "see files")}'
        log(out, log_str)

    acc_all = np.asarray(acc_all)


def build_support_bank(support_images, model, params, text_embeddings, n_way, n_shot, purified=False):
    """
    Build support evidence bank from support images.

    Args:
        support_images: [N*K, C, H, W] support images
        model: tir_coop_lora_model
        params: params object with aux_container
        text_embeddings: [K, D] normalized text embeddings
        n_way: number of ways
        n_shot: number of shots
        purified: if True, only keep top-r tokens per class

    Returns:
        bank: dict mapping class_idx -> [num_tokens, D] tensor
    """
    top_r = getattr(params, 'diag3_top_r', 20)

    with torch.no_grad():
        support_feats = []
        for s_i in range(0, support_images.shape[0], 64):
            batch = support_images[s_i:s_i+64]
            f = model.image_encoder(batch, text_embeddings=text_embeddings, params=params)
            support_feats.append(f.float())
        support_feats = torch.cat(support_feats, dim=0)

    labels = torch.tensor(np.repeat(range(n_way), n_shot), device=support_images.device)

    bank = {}
    for c in range(n_way):
        mask = (labels == c)
        class_tokens = []
        for layer_i in params.tir_layers:
            pre_key = f'pre_tir_patch_layer_{layer_i}'
            post_key = f'post_tir_patch_layer_{layer_i}'
            if pre_key in params.aux_container:
                tokens = params.aux_container[pre_key][mask].float()
                class_tokens.append(tokens)
            if post_key in params.aux_container:
                tokens = params.aux_container[post_key][mask].float()
                class_tokens.append(tokens)

        if class_tokens:
            all_tokens = torch.cat(class_tokens, dim=0)
        else:
            all_tokens = support_feats[mask][:, 1:, :]

        if purified and all_tokens.shape[0] > top_r:
            tokens_norm = F.normalize(all_tokens, dim=-1)
            text_norm = F.normalize(text_embeddings[c:c+1], dim=-1)
            sim = torch.matmul(tokens_norm, text_norm.transpose(-2, -1)).squeeze(-1)
            _, topk_idx = torch.topk(sim, min(top_r, sim.shape[0]), dim=0)
            all_tokens = all_tokens[topk_idx]

        bank[c] = all_tokens

    return bank


def compute_query_bank_matching(query_images, model, params, text_embeddings, support_bank, query_labels, args):
    """
    Compute query to support bank matching scores.

    Args:
        query_images: [Q, C, H, W] query images
        model: tir_coop_lora_model
        params: params object
        text_embeddings: [K, D] normalized text embeddings
        support_bank: dict mapping class -> [num_tokens, D]
        query_labels: [Q] ground truth labels
        args: command line args

    Returns:
        dict with bank_pred, bank_score_true, bank_score_cls_pred, bank_score_best_wrong
    """
    match_topk = getattr(args, 'diag3_match_topk', 5)
    token_topk = getattr(args, 'diag3_token_topk', 10)
    top_r = getattr(args, 'diag3_top_r', 20)

    with torch.no_grad():
        query_feats = []
        for q_i in range(0, query_images.shape[0], 64):
            batch = query_images[q_i:q_i+64]
            f = model.image_encoder(batch, text_embeddings=text_embeddings, params=params)
            query_feats.append(f.float())
        query_feats = torch.cat(query_feats, dim=0)

        query_tokens_list = []
        for layer_i in params.tir_layers:
            post_key = f'post_tir_patch_layer_{layer_i}'
            if post_key in params.aux_container:
                tokens = params.aux_container[post_key].float()
                query_tokens_list.append(tokens)
        if query_tokens_list:
            query_tokens = torch.cat(query_tokens_list, dim=1)
        else:
            query_tokens = query_feats[:, 1:, :]

        Q = query_feats.shape[0]
        K = text_embeddings.shape[0]

        bank_scores = torch.zeros(Q, K, device=query_images.device)

        for c in range(K):
            bank_tokens = support_bank.get(c, torch.zeros(1, query_tokens.shape[-1], device=query_tokens.device))
            if bank_tokens.shape[0] == 0:
                bank_scores[:, c] = -1e4
                continue

            q_norm = F.normalize(query_tokens, dim=-1)
            b_norm = F.normalize(bank_tokens, dim=-1)

            sim = torch.matmul(q_norm, b_norm.transpose(-2, -1))

            topk_vals, _ = torch.topk(sim, min(match_topk, sim.shape[-1]), dim=-1)
            bank_match_scores = topk_vals.mean(dim=-1)

            topk_q_vals, _ = torch.topk(bank_match_scores, min(token_topk, bank_match_scores.shape[-1]), dim=-1)
            bank_scores[:, c] = topk_q_vals.mean(dim=-1)

        bank_pred = bank_scores.argmax(dim=1).cpu().numpy()
        query_labels_t = torch.tensor(query_labels, device=bank_scores.device)
        bank_score_true = bank_scores.gather(1, query_labels_t.unsqueeze(1)).squeeze(1).cpu().numpy()
        bank_score_cls_pred = bank_scores.gather(1, bank_scores.argmax(dim=1, keepdim=True)).squeeze(1).cpu().numpy()

        bank_scores_masked = bank_scores.clone()
        bank_scores_masked[torch.arange(Q, device=bank_scores.device), query_labels_t] = -1e4
        bank_score_best_wrong = bank_scores_masked.max(dim=1).values.cpu().numpy()

    return {
        'bank_pred': bank_pred,
        'bank_score_true': bank_score_true,
        'bank_score_cls_pred': bank_score_cls_pred,
        'bank_score_best_wrong': bank_score_best_wrong,
    }


def compute_diagnostic_summary(episode_results, margin_stats, bank_stats, dataset, args):
    """
    Compute diagnostic summary statistics.
    """
    summary = {'dataset': dataset}

    if episode_results:
        df = pd.DataFrame(episode_results)
        cls_acc = (df['cls_pred'] == df['label']).mean()
        patch_pre_acc = (df['patch_pred_pre_tir'] == df['label']).mean()
        patch_post_acc = (df['patch_pred_post_tir'] == df['label']).mean()

        both_correct = ((df['cls_pred'] == df['label']) & (df['patch_pred_post_tir'] == df['label'])).mean()
        cls_only_correct = ((df['cls_pred'] == df['label']) & (df['patch_pred_post_tir'] != df['label'])).mean()
        patch_only_correct = ((df['cls_pred'] != df['label']) & (df['patch_pred_post_tir'] == df['label'])).mean()
        both_wrong = ((df['cls_pred'] != df['label']) & (df['patch_pred_post_tir'] != df['label'])).mean()

        cls_wrong_df = df[df['cls_pred'] != df['label']]
        if len(cls_wrong_df) > 0:
            cls_wrong_patch_correct = (cls_wrong_df['patch_pred_post_tir'] == cls_wrong_df['label']).mean()
        else:
            cls_wrong_patch_correct = 0.0

        summary['cls_patch'] = {
            'cls_acc': float(cls_acc),
            'patch_pred_pre_tir_acc': float(patch_pre_acc),
            'patch_pred_post_tir_acc': float(patch_post_acc),
            'both_correct_ratio': float(both_correct),
            'cls_only_correct_ratio': float(cls_only_correct),
            'patch_only_correct_ratio': float(patch_only_correct),
            'both_wrong_ratio': float(both_wrong),
            'cls_wrong_patch_correct_ratio': float(cls_wrong_patch_correct),
            'num_queries': len(df),
            'num_cls_correct': int((df['cls_pred'] == df['label']).sum()),
            'num_cls_wrong': int((df['cls_pred'] != df['label']).sum()),
        }

    margin_summary = {}
    for tir_type in ['pre_tir', 'post_tir']:
        for layer_key in margin_stats.get(tir_type, {}):
            for split in ['support', 'query']:
                key = f'{tir_type}_{layer_key}_{split}'
                margins = np.array(margin_stats[tir_type][layer_key][split])
                if len(margins) > 0:
                    margin_summary[key] = {
                        'margin_mean': float(np.mean(margins)),
                        'margin_std': float(np.std(margins)),
                        'positive_margin_ratio': float(np.mean(margins > 0)),
                        'negative_margin_ratio': float(np.mean(margins < 0)),
                        'count': len(margins),
                    }
    summary['support_query_margin'] = margin_summary

    if bank_stats:
        df_bank = pd.DataFrame(bank_stats)

        for bank_type in ['raw', 'purified']:
            prefix = f'{bank_type}_bank'
            bank_acc = (df_bank[f'{prefix}_pred'] == df_bank['label']).mean()

            cls_correct_mask = df_bank['cls_pred'] == df_bank['label']
            cls_wrong_mask = df_bank['cls_pred'] != df_bank['label']

            bank_acc_cls_correct = df_bank.loc[cls_correct_mask, f'{prefix}_pred'] == df_bank.loc[cls_correct_mask, 'label']
            bank_acc_cls_wrong = df_bank.loc[cls_wrong_mask, f'{prefix}_pred'] == df_bank.loc[cls_wrong_mask, 'label']

            hard_neg_attr = df_bank[f'{prefix}_score_cls_pred'] > df_bank[f'{prefix}_score_true']
            hard_neg_attr_cls_correct = hard_neg_attr[cls_correct_mask].mean() if cls_correct_mask.sum() > 0 else 0.0
            hard_neg_attr_cls_wrong = hard_neg_attr[cls_wrong_mask].mean() if cls_wrong_mask.sum() > 0 else 0.0

            bank_margin_cls_correct = df_bank.loc[cls_correct_mask, f'{prefix}_score_true'].mean() if cls_correct_mask.sum() > 0 else 0.0
            bank_margin_cls_wrong = df_bank.loc[cls_wrong_mask, f'{prefix}_score_true'].mean() if cls_wrong_mask.sum() > 0 else 0.0

            key = bank_type
            summary.setdefault('support_bank_matching', {})[key] = {
                'bank_match_acc': float(bank_acc),
                'bank_margin_cls_correct': float(bank_margin_cls_correct),
                'bank_margin_cls_wrong': float(bank_margin_cls_wrong),
                'hard_negative_attraction_ratio_cls_correct': float(hard_neg_attr_cls_correct),
                'hard_negative_attraction_ratio_cls_wrong': float(hard_neg_attr_cls_wrong),
                'num_queries': len(df_bank),
            }

    summary['summary'] = 'Diagnostic results saved to CSV files'
    return summary


# --- main ---
    acc_mean = np.mean(acc_all)
    acc_std = np.std(acc_all)
    log_str = dataset[:4] + ' %d Test Acc = %4.2f%% +- %4.2f%%' %(iter_num,  acc_mean, 1.96* acc_std/np.sqrt(iter_num))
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
