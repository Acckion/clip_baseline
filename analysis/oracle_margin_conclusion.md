# Patch 重要性由判别关系决定而非分布形状：Oracle 协方差 Margin 实验报告

## 1. 研究问题

### 核心假设

如果能够获得足够准确的类别均值和协方差，由此计算出的分布感知 patch margin，是否能比原始 cosine margin 更准确地识别关键 patch，并进一步指导模型训练、提升 query accuracy？

### 动机

现有项目中的 patch margin 基于 cosine similarity：

$$m_p^{cos} = s(z_p, \mu_y) - s(z_p, \mu_h)$$

其中 $z_p$ 是 patch token，$\mu_y$ 是正确类别 prototype，$\mu_h$ 是 hardest negative 类别 prototype，$s$ 是 cosine similarity。

该 margin 只考虑类别中心，没有考虑类别内部的变化方向和类间分布重叠。如果加入协方差信息（Mahalanobis distance 或 Gaussian NLL），理论上可以更准确地判断一个 patch 属于哪个类别分布。

### 假设拆分

本次实验只验证**第二部分**：

1. ~~准确的文本→统计量预测模型~~ （不涉及）
2. **准确的类别统计量 → 更准确的 patch margin → 利用 margin 改善模型 → accuracy 提升**

使用 Oracle（直接从数据估计完美统计量）隔离第一部分的误差。

---

## 2. 实验设计

### 2.1 Oracle 类别统计量构造

对每个 episode，从 support + query 数据中按类别统计：

**均值：**
$$\mu_c = \frac{1}{N_c}\sum_{i:y_i=c} f_i$$

**对角协方差：**
$$\Sigma_c^{diag} = \text{diag}(\sigma_{c,1}^2, \dots, \sigma_{c,d}^2)$$

**Shrinkage 协方差：**
$$\Sigma_c^{shr} = (1-\lambda)\Sigma_c + \lambda \sigma_c^2 I$$

**共享协方差：**
$$\Sigma_{shared} = \frac{1}{C}\sum_c \Sigma_c$$

其中 $f_i$ 是 patch token（512维投影空间），所有统计量在 512 维特征空间中计算。

### 2.2 分布感知 Margin

**Mahalanobis margin：**
$$m_p^{cov} = D_h(z_p) - D_y(z_p)$$

其中 $D_c(z_p) = (z_p - \mu_c)^\top \Sigma_c^{-1} (z_p - \mu_c)$。

**Gaussian NLL margin：**
$$m_p^{nll} = \text{NLL}_h(z_p) - \text{NLL}_y(z_p)$$

其中 $\text{NLL}_c(z_p) = \frac{1}{2}[D_c(z_p) + \log|\Sigma_c|]$。

### 2.3 诊断指标

**C1. Patch Removal Test：** 按不同 margin 排序 patch，移除 top positive / most negative / lowest abs / random，观察 accuracy 变化。

**C2. Counterfactual Contribution Correlation：** 计算每个 patch 的真实反事实贡献 $I_p = M(x) - M(x^{-p})$（移除该 patch 后全局 margin 的变化），与 margin 预测值的相关性。

**C3. Destructive Patch Detection：** 检测"破坏性 patch"（移除后纠正错误预测），计算 ROC-AUC。

### 2.4 训练实验

在 `coop_lora_trainer.py` 中集成 Oracle margin，测试：

- **Stage 2：** 推理时 patch 重加权 $w_p = \text{softmax}(m_p / \tau)$
- **Stage 3：** 训练时样本级重加权 $w_x = 1 + \alpha \cdot r_x$，其中 $r_x$ 是低 margin patch 比例
- **Stage 4：** 边界 patch 对比学习 loss

### 2.5 实验配置

- 数据集：EuroSAT（5-way 5-shot）
- 模型：CLIP ViT-B/16 + CoOp + LoRA
- 训练：100 epochs / episode，20 episodes
- 诊断：200 episodes

---

## 3. 实验结果

### 3.1 Stage 1：Oracle Margin 诊断

#### C2. Counterfactual Contribution Correlation

| Margin 类型 | Pearson | Spearman | Per-sample Pearson |
|-------------|---------|----------|-------------------|
| **Cosine** | **0.6011** | **0.5757** | **0.9917** |
| Mahalanobis (diagonal) | 0.1218 | 0.1214 | 0.2744 |
| Mahalanobis (shared) | 0.1609 | 0.1612 | 0.3255 |
| Mahalanobis (shrinkage) | 0.1425 | 0.1390 | 0.3201 |
| NLL (diagonal) | 0.1419 | 0.1471 | 0.2744 |

**Cosine margin 与反事实贡献的相关性是 Mahalanobis 的 3.7 倍。** 这是最关键的发现：知道一个 patch 与类别中心的距离，就能很好地预测它对分类的重要性；而额外知道类别分布形状（协方差）反而引入噪声、降低预测能力。

#### C1. Patch Removal Test

| Margin | Remove Type | Avg Acc Change |
|--------|-------------|---------------|
| cosine | top_positive | **-0.0264** |
| maha_diagonal | top_positive | -0.0146 |
| maha_shared | top_positive | -0.0175 |
| cosine | most_negative | **+0.0427** |
| maha_diagonal | most_negative | +0.0332 |
| maha_shared | most_negative | +0.0379 |

- **移除 top positive patch**：cosine 识别的 patch 被移除后 accuracy 下降更多（-0.0264 vs -0.0146），说明 cosine 更准确地识别了真正重要的 patch。
- **移除 most negative patch**：cosine 识别的 patch 被移除后 accuracy 提升更多（+0.0427 vs +0.0332），说明 cosine 更准确地识别了有害 patch。

#### C3. Destructive Patch Detection

| Margin | ROC-AUC | PR-AUC |
|--------|---------|--------|
| cosine | 0.4640 | 0.3712 |
| maha_diagonal | 0.4941 | 0.3711 |
| maha_shared | 0.4818 | 0.3710 |

所有方法的 AUC 接近随机（~0.5），破坏性 patch 极其稀少（比例 0.0006），无法有效检测。

#### Go/No-Go 判定

| 条件 | 结果 | 判定 |
|------|------|------|
| CF correlation: cosine > maha | 0.60 vs 0.16 | **FAIL** |
| Destructive AUC: maha > cosine + 0.02 | 0.49 vs 0.46 | 边缘 PASS |
| Neg removal 改善 margin | 所有方法均通过 | PASS |

**整体判定：NO-GO** — 协方差 margin 在预测反事实贡献上远不如 cosine margin。

### 3.2 Stage 2-4：训练实验

| 方法 | Accuracy | ± std |
|------|----------|-------|
| Baseline (CoOp+LoRA) | 91.53% | ± 2.22% |
| Oracle (reweight + contrastive + infer) | 92.07% | ± 2.27% |

**提升 +0.54%，在标准差范围内，不显著。**

即使使用完美统计量（Oracle），协方差引导的训练也没有带来显著提升。这排除了"统计量估计不准"这一潜在解释——问题不在估计质量，而在协方差信息本身对 patch 判别没有帮助。

---

## 4. 结论

### 核心结论

**Patch 重要性主要由其与类别中心的直接判别关系决定，而不是类别全局分布形状。**

### 证据链

1. **反事实贡献预测**：Cosine margin 与 patch 真实反事实贡献的相关性是 Mahalanobis 的 3.7 倍（Pearson 0.60 vs 0.16）。分布信息不仅没有帮助，反而引入噪声。

2. **Patch removal 行为**：Cosine 更准确地识别了重要 patch（移除后 accuracy 下降更大）和有害 patch（移除后 accuracy 提升更大）。

3. **Oracle 训练实验**：即使使用完美统计量，协方差引导的训练也没有显著提升 accuracy（+0.54%，不显著）。如果分布形状真的重要，Oracle 上界应该有明显收益。

### 机制解释

Patch 重要性的本质是**该 patch 与哪个类别中心更接近**——这是一个**局部判别问题**。类别协方差描述的是**类内所有样本的全局散布模式**，但单个 patch 的判别力并不取决于它在全局分布中的位置，而是取决于它与决策边界的方向关系。

Cosine similarity 天然捕捉了这种方向判别性（$z_p^\top \mu_c / \|z_p\| \|\mu_c\|$ 衡量的是 $z_p$ 与 $\mu_c$ 的方向一致性），而 Mahalanobis distance 试图用全局分布来解释局部判别，反而引入了与 patch 判别力无关的信号（如类内方差大的方向）。

### 限定条件

- 在 **CLIP ViT-B/16 + 512 维投影空间**下成立
- 适用于 **5-way 5-shot** cross-domain few-shot learning 设置
- 协方差是从 patch token 池化估计的（196 patches × n_shot 样本），估计质量受样本量限制
- 不排除在极端类间重叠或高维稀疏场景下协方差可能有价值

### 后续建议

无需继续接入 text-to-mean/covariance predictor。现有 cosine margin 已足够，项目应转向其他方向。

---

## 5. 实验文件

| 文件 | 用途 |
|------|------|
| `oracle_cov_margin.py` | 核心数学库（协方差估计、margin 计算、权重、诊断） |
| `oracle_margin_diagnose.py` | Stage 1 诊断脚本 |
| `oracle_margin_stage234.py` | Stages 2-4 训练实验包装器 |
| `options/options_coop_lora.py` | Oracle 相关 CLI 参数 |
| `coop_lora_trainer.py` | 集成 Oracle 代码（训练循环 + 评估） |

### 运行命令

```bash
# Stage 1: 诊断
python oracle_margin_diagnose.py \
    -dataset EuroSAT -n_shot 5 \
    -data_path /media/data2/fbh/cdfsl_dataset \
    -n_episodes 200 -seed 1

# Stage 2-4: 训练
python coop_lora_trainer.py \
    -dataset EuroSAT -n_shot 5 \
    -data_path /media/data2/fbh/cdfsl_dataset \
    -backbone ViT-B/16 -encoder both -position all \
    -params q k v -r 16 -alpha 8 -dropout_rate 0.25 \
    -base_lr 0.001 -lora_lr 2e-4 -coop_lr 2e-3 \
    -n_ctx 4 -ctx_init "a photo of a" \
    -seed 1 -total_epoch 100 -test_iter_num 20 \
    --oracle_boundary_reweight --oracle_boundary_alpha 0.5 \
    --oracle_boundary_contrastive --oracle_bc_beta 0.1 \
    --oracle_infer_weight --oracle_infer_tau 0.1 \
    --oracle_margin_type mahalanobis --oracle_cov_type diagonal
```
