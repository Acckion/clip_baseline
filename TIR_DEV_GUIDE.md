# TIR-CoopLoRA 论文复现指南

## 目标

复现论文 **"TIR: Addressing Exacerbated Attention Sink for Source-Free Cross-Domain Few-Shot Learning"**

创建一个**同时包含 TIR、LoRA、Coop 三种技术**的版本：
- **Coop**: Prompt Learning (上下文提示学习)
- **LoRA**: 低秩适配器 (提高微调效率)
- **TIR**: Token Importance Recalibration (抑制 easy tokens，增强 discriminative tokens)

## 文件结构

```
原始文件（不修改）:
├── coop_lora_trainer.py          # Baseline ✅ 
├── options/options_coop_lora.py  # Baseline ✅
└── clip/model.py                 # ✅ 绝对不修改

开发文件:
└── tir_coop_lora_trainer.py     # TIR + LoRA + Coop 合一版本
```

## 开发步骤

### 步骤 1: 复制并重命名

```bash
cp coop_lora_trainer.py tir_coop_lora_trainer.py
```

### 步骤 2: 在复制文件中添加 TIR 模块

在 `tir_coop_lora_trainer.py` 中添加：

```python
class TIRModule(nn.Module):
    """
    Token Importance Recalibration Module
    论文: 根据与文本的相似度重校准视觉token权重
    """
    def __init__(self, visual_dim=768, text_dim=512, alpha=3.0, beta=0.5, k=5):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.k = k
        self.proj = nn.Linear(visual_dim, text_dim)
        self.ln = nn.LayerNorm(visual_dim)

    def forward(self, visual_tokens, text_embeddings):
        """
        visual_tokens: [B, M, D_v] - B=batch, M=token数, D_v=视觉维度
        text_embeddings: [B, K, D_t] - K=类数, D_t=文本维度
        """
        B, M, D_v = visual_tokens.shape
        K = text_embeddings.shape[1]

        projected = self.ln(visual_tokens)
        projected = self.proj(projected)
        projected_norm = F.normalize(projected, dim=-1)
        text_norm = F.normalize(text_embeddings, dim=-1)

        similarity = torch.matmul(projected_norm, text_norm.transpose(-2, -1))

        k = min(self.k, K)
        topk_values, topk_indices = torch.topk(similarity, k, dim=-1)

        binary_matrix = torch.zeros_like(similarity)
        for b in range(B):
            for k_idx in range(k):
                binary_matrix[b, topk_indices[b, k_idx], k_idx] = 1.0

        sum_scores = binary_matrix.sum(dim=-1)
        weights = torch.ones_like(sum_scores)
        mask = sum_scores > 0
        weights[mask] = 1 - self.beta * (sum_scores[mask] - self.alpha)
        weights = torch.clamp(weights, min=0.0, max=2.0)

        recalibrated_features = weights.unsqueeze(-1) * visual_tokens
        return recalibrated_features
```

### 步骤 3: 修改 CustomCLIP 添加 TIR

在 CustomCLIP 的 forward 中，找到视觉编码器输出后、TIR 计算前的地方插入 TIR：

```python
class CustomCLIP(nn.Module):
    def __init__(self, args, classnames, clip_model, params, ...):
        # ... 原有初始化 ...

        # 添加 TIR 模块（在 LoRA 和 Coop 的基础上）
        self.tir_layers = [8, 10]  # 论文建议的层
        self.tir_modules = nn.ModuleDict()
        for layer_idx in self.tir_layers:
            self.tir_modules[str(layer_idx)] = TIRModule(
                visual_dim=768,
                text_dim=512,
                alpha=3.0,
                beta=0.5,
                k=5
            )

    def forward(self, image, label=None, sp_img=None):
        # ... text encoder 保持不变 ...

        # 视觉编码器 - 在 transformer block 之间插入 TIR
        image_features = self.image_encoder(image, text_embeddings=text_features, params=params)

        # ... 其余保持不变 ...
```

### 步骤 4: 修改图像编码器以支持 TIR

TIR 需要在视觉 transformer 的指定层应用，需要修改图像编码器的 forward：

```python
class TIRVisionTransformer(nn.Module):
    """
    在视觉 Transformer 的指定层插入 TIR 模块
    """
    def __init__(self, base_visual, tir_layers=[8, 10], alpha=3.0, beta=0.5, k=5):
        super().__init__()
        self.base_visual = base_visual
        self.tir_layers = tir_layers
        self.tir_modules = nn.ModuleDict()

        for layer_idx in tir_layers:
            self.tir_modules[str(layer_idx)] = TIRModule(
                visual_dim=base_visual.width,
                text_dim=512,
                alpha=alpha,
                beta=beta,
                k=k
            )

    def forward(self, x, text_embeddings=None, params=None):
        # 标准 ViT forward，但在指定层应用 TIR
        x = self.base_visual.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        x = torch.cat([self.base_visual.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], dim=1)
        x = x + self.base_visual.positional_embedding.to(x.dtype)
        x = self.base_visual.ln_pre(x)
        x = x.permute(1, 0, 2)

        for i, block in enumerate(self.base_visual.transformer.resblocks):
            x = block(x, is_visual=True, params=params)

            # 在指定层应用 TIR
            if i in self.tir_layers and text_embeddings is not None:
                # 分离 cls token 和 visual tokens
                cls_token = x[0:1, :, :]
                visual_tokens = x[1:, :, :]

                # 应用 TIR
                recalibrated = self.tir_modules[str(i)](visual_tokens, text_embeddings)

                # 合并
                x = torch.cat([cls_token, recalibrated], dim=0)

        x = x.permute(1, 0, 2)
        x = self.base_visual.ln_post(x[:, 0, :])
        if self.base_visual.proj is not None:
            x = x @ self.base_visual.proj

        return x
```

### 步骤 5: 更新 CustomCLIP 使用 TIRVisionTransformer

```python
class CustomCLIP(nn.Module):
    def __init__(self, args, classnames, clip_model, params, tir_layers=[8, 10], alpha=3.0, beta=0.5, k=5):
        # ... 其余初始化不变 ...
        self.image_encoder = TIRVisionTransformer(clip_model.visual, tir_layers, alpha, beta, k)
        # ... 其余不变 ...
```

## 测试命令

### 测试 1: 确认原始 CoopLoRA 正常工作

```bash
ssh -l lkr LKR
cd /media/data2/fbh/clip-baseline
conda activate lkr2

timeout 120 python -u coop_lora_trainer.py \
  -dataset EuroSAT \
  -data_path /media/data2/fbh/cdfsl_dataset/ \
  -n_shot 5 \
  -total_epoch 2
```

测试 20episodes，确认能工作并记录结果

### 测试 2: 测试 TIR-CoopLoRA

```bash
timeout 300 python -u tir_coop_lora_trainer.py \
  -dataset EuroSAT \
  -data_path /media/data2/fbh/cdfsl_dataset/ \
  -n_shot 5 \
  -total_epoch 5
```

预期：准确率 >= Baseline 

## 论文关键参数

| 参数 | 值 | 说明 |
|------|-----|------|
| visual_dim | 768 | ViT-B/16 视觉维度 |
| text_dim | 512 | CLIP text embedding 维度 |
| alpha | 3.0 | TIR 选择阈值 |
| beta | 0.5 | 权重缩放因子 |
| k | 5 | 每个类选择 top-k tokens |
| tir_layers | [8, 10] | TIR 插入的 transformer 层 |

## 验证标准

| 测试项 | 预期结果 |
|--------|----------|
| Baseline CoopLoRA | 正常工作，~77% 准确率 |
| TIR-CoopLoRA 单独测试 | 无 NaN，维度正确 |
| TIR-CoopLoRA 5 epochs | 准确率 >= Baseline |
| 对比 | TIR vs CoopLoRA 准确率对比 |

## 禁止事项

1. ❌ 不要修改 `coop_lora_trainer.py`
2. ❌ 不要修改 `clip/model.py`
3. ❌ 不要修改 `options/options_coop_lora.py`
4. ❌ 不要同时改多个文件
5. ❌ 不要跳过测试直接跑完整训练

## 技术说明

### TIR + LoRA + Coop 三者如何协同

1. **Coop (Context Prompt)**: 学习可学习的上下文提示，增强模型适应能力
2. **LoRA (Low-Rank Adaptation)**: 在注意力矩阵上添加低秩分解，减少微调参数量
3. **TIR (Token Importance Recalibration)**: 根据与文本的相似度重新校准视觉 token 权重，抑制 easy tokens

### 为什么需要三者结合

- Coop 和 LoRA 已经证明能有效提升 few-shot 学习效果
- TIR 专门解决 CLIP 中的 attention sink 问题
- 论文声称结合三者能进一步提升跨域小样本学习的效果

### 实现注意事项

1. **TIR 不修改 LoRA 参数**：TIR 只调整视觉特征，不影响 LoRA 的微调
2. **TIR 在视觉编码器内部应用**：影响的是视觉特征，对文本编码器无影响
3. **保持 Coop 提示学习不变**：Coop 的提示仍然用于文本侧