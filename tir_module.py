import torch
import torch.nn as nn
import torch.nn.functional as F


class TokenImportanceRecalibration(nn.Module):
    """
    TIR Module: Token Importance Recalibration
    Dynamically re-weights visual tokens according to their semantic discriminability
    during target-domain fine-tuning.
    """
    def __init__(self, visual_dim, text_dim, alpha=3.0, beta=0.5, k=5):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.k = k

        self.visual_proj = nn.Linear(visual_dim, text_dim)
        self.layer_norm = nn.LayerNorm(visual_dim)

    def forward(self, visual_tokens, text_embeddings):
        """
        Args:
            visual_tokens: [B, M, D_v] - B batch, M tokens, D_v visual dim
            text_embeddings: [B, K, D_t] - B batch, K classes, D_t text dim
        Returns:
            recalibrated_features: [B, M, D_v] - same shape as input
            sum_scores: [B, M] - the sum score for each token (for analysis)
        """
        B, M, D_v = visual_tokens.shape
        K = text_embeddings.shape[1]

        projected = self.layer_norm(visual_tokens)
        projected = self.visual_proj(projected)

        projected_norm = F.normalize(projected, dim=-1)
        text_norm = F.normalize(text_embeddings, dim=-1)

        similarity = torch.matmul(projected_norm, text_norm.transpose(-2, -1))

        topk_values, topk_indices = torch.topk(similarity, self.k, dim=-1)

        binary_matrix = torch.zeros_like(similarity)
        for i in range(B):
            for j in range(K):
                for idx in topk_indices[i, j]:
                    binary_matrix[i, idx, j] = 1.0

        sum_scores = binary_matrix.sum(dim=-1)

        weights = torch.ones_like(sum_scores)
        mask = sum_scores > 0
        weights[mask] = 1 - self.beta * (sum_scores[mask] - self.alpha)

        weights = torch.clamp(weights, min=0.0, max=2.0)

        recalibrated_features = weights.unsqueeze(-1) * visual_tokens

        return recalibrated_features, sum_scores


class TIRVisionTransformer(nn.Module):
    """
    Vision Transformer with TIR modules inserted at specific layers.
    Based on the paper, TIR is inserted between blocks 8-9 and 10-11.
    """
    def __init__(self, base_vit, alpha=3.0, beta=0.5, k=5, tir_layers=[8, 10]):
        super().__init__()
        self.base_vit = base_vit
        self.tir_layers = tir_layers
        self.tir_modules = nn.ModuleDict()

        visual_dim = base_vit.width
        text_dim = base_vit.width

        for layer_idx in tir_layers:
            self.tir_modules[str(layer_idx)] = TokenImportanceRecalibration(
                visual_dim, text_dim, alpha, beta, k
            )

    def forward(self, x, text_embeddings=None, params=None):
        if params is None:
            class _P:
                aux_container = {}
                aux_param = 9999
            params = _P()

        x = self.base_vit.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1)
        x = x.permute(0, 2, 1)
        x = torch.cat([
            self.base_vit.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device),
            x
        ], dim=1)
        x = x + self.base_vit.positional_embedding.to(x.dtype)
        x = self.base_vit.ln_pre(x)
        x = x.permute(1, 0, 2)

        for i, block in enumerate(self.base_vit.transformer.resblocks):
            params.aux_container['visual_block_id'] = i
            x = block(x, is_visual=True, params=params)

            if i in self.tir_layers and text_embeddings is not None:
                B, M_plus_1, D = x.shape
                cls_token = x[:, 0:1, :]
                visual_tokens = x[:, 1:, :]
                recalibrated, sum_scores = self.tir_modules[str(i)](visual_tokens, text_embeddings)
                x = torch.cat([cls_token, recalibrated], dim=1)

        x = x.permute(1, 0, 2)
        x = self.base_vit.ln_post(x[:, 0, :])

        if self.base_vit.proj is not None:
            x = x @ self.base_vit.proj

        return x