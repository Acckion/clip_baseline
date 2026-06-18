# CoOp+LoRA 特征空间协方差诊断实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: compose:execute (inline, in this session) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 CoOp+LoRA 适配后的 512-d 投影特征空间上，运行与 Step 6 协议严格一致的 11-方法协方差分类诊断，判定协方差增益在 CoOp+LoRA 特征空间中是否仍然存在。

**Architecture:** 新建独立脚本 `analysis/diagnose_maha_coop_lora.py`，结构镜像 `analysis/diagnose_maha_fixed_mean.py`（episode 采样、local/global 标签映射、sanity checks、11 个分类器、paired comparison），但把图像编码器从 raw OpenAI CLIP 替换为 **per-episode finetuned CoOp+LoRA**（即 `coop_lora_trainer.py:2194 finetune()` 跑出 ~51% baseline 的真实路径，LKR 上无已保存 checkpoint 时的唯一合法复现）。text prototype 来自同一个 CoOp 模型的 learned prompt learner（方法 A），与 5-shot image prototype（B–G）、oracle image prototype（I–K）做对比。

**Tech Stack:** Python 3.10, PyTorch 2.5.1+CUDA12.1, clip (OpenAI), loralib, data.datamgr/TransformLoader, options.options_coop_lora.parse_args

---

## 文件结构

**新增**:
- `analysis/diagnose_maha_coop_lora.py` — 主诊断脚本（~1500 行）
- `analysis/coop_lora_diagnosis/run_diagnose_maha_coop_lora.sh` — 服务器端运行脚本
- `analysis/coop_lora_diagnosis/ISIC_coop_lora_fixed_mean_seeds1_2_3_ep200.{json,csv,md}` — 报告输出

**不修改**:
- `coop_lora_trainer.py`（文件含 `<<<<<<<` 未提交冲突标记，baseline 不污染）
- `tir_coop_lora_trainer.py`
- `analysis/diagnose_maha_fixed_mean.py`（Step 6 对照脚本不动）
- `options/options_coop_lora.py`

**复用**:
- `analysis/diagnose_maha_fixed_mean.py` — episode 采样、active_global_classes、shared covariance、sanity checks、paired comparison、QDA 数值诊断、aggregate 脚本结构
- `clip/`（OpenAI CLIP，含项目魔改的 `Transformer.forward(x, is_visual, params=None)`，`params=None` 走 dummy 分支，无需 `aux_container`）
- `data/datamgr.py:TransformLoader`、`data/dataset.py:SimpleDataset`
- `loralib/utils.py:apply_lora / get_lora_parameters`
- `methods/metric_base_clip.py`（本次不直接用，但与 baseline 协议一致需 import 通过）

**分支**: `margin-test-clean` (HEAD `baa210c`)。用户已在上一轮明确选择"在 margin-test-clean 上直接做"（不走 worktree）。

---

## 关键设计决策

### 决策 1：没有 checkpoint → per-episode finetune from CLIP+CoOp-init

LKR 上 `output/checkpoints/` 为空（`find` 已确认）。spec 第 2 节要求"加载一个已经训练完成的 CoOp+LoRA checkpoint"，本计划采用**per-episode 100-epoch finetune from scratch**（与 `coop_lora_trainer.py:finetune()` 完全一致），extraction 时模型已 frozen。报告 `## Checkpoint verification` 段明确写出此约束。

### 决策 2：feature extraction 调用 `clip/model.py` 的 dummy params 分支

`clip/model.py:277-286` 显式处理 `params is None`（创建 dummy `_P`），`Transformer.forward`、`ResidualAttentionBlock.forward`、`VisionTransformer.forward` 全部可走这条路径。**finetune 阶段和 extraction 阶段都使用 `params=None`**，避免复制 `TextEncoder` 的 12-block 列表逻辑。

### 决策 3：复用 `diagnose_maha_fixed_mean.py` 的 Step 6 协议

- `split_pool_per_class(...)` — 把 novel split 50/50 拆 oracle/eval pool
- `sample_episode_from_eval_pool(...)` — 从 eval pool 抽 5-way 5-shot
- 11 个分类器（`_diag_maha / _diag_qda / _diag_shared_maha / _diag_cosine / _diag_euclidean_norm / _diag_euclidean_raw / full_stat_*`）和 6 个 sanity checks
- 全部照搬，**只替换**：图像编码路径（`clip_model.encode_image(image)` via `params=None`）、text prototype 来自 CoOp learned prompt learner（方法 A）。

### 决策 4：finetune 循环最小复刻（避免 import `coop_lora_trainer`）

`coop_lora_trainer.py:25-28` 的 `from rw_cpac import ...` 和 `from margin_sharpen import ...` 在 `margin-test-clean@baa210c` 上文件不存在。**不 import `coop_lora_trainer`**，在 `analysis/diagnose_maha_coop_lora.py` 内构造：
1. `load_clip_to_cpu(args.backbone)` — 复制 `coop_lora_trainer.py:38-53`
2. `apply_lora(args, clip_model)` — 直接 from `loralib.utils`
3. `CoOpPromptLearner` — 复制 `coop_lora_trainer.py:PromptLearner` 核心，去掉 vpt/txt2visual_proj/txt_w 分支
4. `CoOpTextEncoder` — 用 `clip_model.transformer` + `clip_model.ln_final` + `clip_model.text_projection` 直接拼装（因为 `params=None` 在 `Transformer.forward` 内部已处理）
5. `finetune_on_support(model, support_loader, n_way, n_shot, n_epoch, coop_lr, lora_lr)` — 复制 `coop_lora_trainer.py:2757-2963` 的核心训练循环（logit_scale 4，AdamW for LoRA，SGD for CoOp）
6. `extract_image_cls(model, image_loader)` — 一次 forward 取 CLS（`clip_model.encode_image` 走 `params=None`）
7. `extract_text_prototypes(model, classnames)` — 走 CoOp 的 learned prompt learner

### 决策 5：episode 级缓存（避免重复编码）

per (seed, episode_id, active_classes) 缓存：
- `model`（finetune 后），frozen in `.eval()` mode
- `oracle_pool_features[Q_oracle, 512]` — oracle pool 所有图像过 finetune 后的 encoder 一次
- `support_features[25, 512]`
- `query_features[75, 512]`
- `text_prototypes[5, 512]` (raw + L2-normed)
- `aux_meta: dict` — 启动 banner 里的所有 flag + sanity check status

每个 episode 算一次 finetune + 1 次 forward on (~5000 oracle + 25 support + 75 query) ≈ 30-60s/ep × 200 ep × 3 seeds ≈ 5-10 小时。

### 决策 6：QDA logdet sweep

硬编码 `--beta_logdet_values` 默认 `'0.0,0.001953125,0.01,0.1,1.0'`（spec §8）。

### 决策 7：输出文件命名

- `analysis/coop_lora_diagnosis/ISIC_coop_lora_fixed_mean_seeds1_2_3_ep200.json` — 全量 per-seed 结果（per-episode 准确率、QDA 诊断、active classes、label mapping）
- `analysis/coop_lora_diagnosis/ISIC_coop_lora_fixed_mean_seeds1_2_3_ep200.csv` — 11 方法 × 3 seeds × per-class acc / mean / std / 95% CI
- `analysis/coop_lora_diagnosis/ISIC_coop_lora_fixed_mean_seeds1_2_3_ep200.md` — 报告（按 spec §十 结构）

---

## Task 结构

### Task 1：项目骨架 + 启动 banner + 数据加载

**Covers:** §二 (启动 banner), §三 (数据协议), §四 (数据加载)

**Files:**
- Create: `analysis/diagnose_maha_coop_lora.py` (1-300)

- [ ] **Step 1.1**：创建 `analysis/diagnose_maha_coop_lora.py` 头部 — 文档字符串（说明与 Step 6 唯一区别是 feature encoder 换为 CoOp+LoRA）、`imports`（os/sys/json/argparse/collections/numpy/torch/torch.nn.functional）、`PROJ_DIR` 加入 sys.path、argparse 全部参数（按 spec §1-§8 + `--smoke`、`--quick_text_baseline`、`--out_tag` 三个 flag）

- [ ] **Step 1.2**：写 `BUILTIN_CLASSNAMES` 字典（4 个数据集，与 `coop_lora_trainer.py:2246-2350` 的 label_names 完全一致）

- [ ] **Step 1.3**：写 `start_banner(args, seeds)` 打印 spec §二 要求的所有字段（checkpoint 路径——"无 saved checkpoint；per-episode 100-epoch finetune from CLIP+CoOp-init"；dataset；n_way/n_shot；CoOp/LoRA 加载状态——"CoOp prompt learner + LoRA r=4 初始化"；image encoder frozen；prompt learner frozen during extraction；feature dimension 512；final feature 是 post-projection；text prototype 是 learned CoOp prototype）

- [ ] **Step 1.4**：写 `get_image_transform`、`load_novel_split`、`build_index_by_class`

- [ ] **Step 1.5**：自检（dryrun，不调 GPU）

```bash
cd /media/data2/fbh/clip-baseline
/media/data1/miniconda3/envs/lkr2/bin/python -c "
import sys; sys.path.insert(0, 'analysis')
sys.argv = ['x', '--smoke', '--seeds', '1']
from diagnose_maha_coop_lora import (parse_args, start_banner, BUILTIN_CLASSNAMES,
    get_image_transform, load_novel_split, build_index_by_class)
args = parse_args()
start_banner(args, [1])
ds = load_novel_split(args.dataset, args.data_path)
print(f'  loaded novel split: {len(ds.image_list)} images')
idx_by_c = build_index_by_class(ds)
print(f'  classes: {sorted(idx_by_c.keys())}  counts: {[(c, len(v)) for c, v in sorted(idx_by_c.items())]}')
"
```

Expected: banner 出现；`loaded novel split: <N> images`（ISIC 应 ~1015），7 个类，每类 ~145 张。无 traceback。

- [ ] **Step 1.6**：commit

```bash
git add analysis/diagnose_maha_coop_lora.py
git commit -m "feat(analysis): scaffold CoOp+LoRA covariance diagnosis (banner + data load)"
```

### Task 2：池子划分 + episode 采样（照搬 Step 6）

**Covers:** §三 (1, 2, 3, 4), §九 (sanity 6: 池子不重合)

**Files:**
- Modify: `analysis/diagnose_maha_coop_lora.py` (新增 ~150 行)

- [ ] **Step 2.1**：照搬 `split_pool_per_class(idx_by_class, oracle_ratio, seed)`（用 `np.random.RandomState(seed*1000+7)` 保可复现）

- [ ] **Step 2.2**：照搬 `sample_episode(eval_pool, idx_by_class, n_way, n_shot, n_query, seed, episode_id)`（返回 8 元 dict：active_global_classes、support/query paths、support/query labels local/global）

- [ ] **Step 2.3**：写 `verify_pool_disjoint(oracle_pool, eval_pool, idx_by_class, n_check_classes=3, seed=0)`（sanity 6）

- [ ] **Step 2.4**：自检

```bash
cd /media/data2/fbh/clip-baseline
/media/data1/miniconda3/envs/lkr2/bin/python -c "
import sys; sys.path.insert(0, 'analysis')
from diagnose_maha_coop_lora import (parse_args, load_novel_split, build_index_by_class,
    split_pool_per_class, sample_episode, verify_pool_disjoint)
args = parse_args()
ds = load_novel_split(args.dataset, args.data_path)
idx_by_c = build_index_by_class(ds)
oracle_pool, eval_pool = split_pool_per_class(idx_by_c, args.oracle_pool_ratio, seed=1)
print(f'oracle / eval sizes: {sum(len(v) for v in oracle_pool.values())} / {sum(len(v) for v in eval_pool.values())}')
assert verify_pool_disjoint(oracle_pool, eval_pool, idx_by_c, n_check_classes=7, seed=1)
print('  sanity 6: oracle/eval disjoint: PASS')
ep = sample_episode(eval_pool, idx_by_c, 5, 5, 15, seed=1, episode_id=0)
print(f'  ep 0: active={ep[\"active_global_classes\"]}  sp={len(ep[\"support_paths\"])}  qry={len(ep[\"query_paths\"])}')
"
```

Expected: oracle/eval 比例 ≈ 1:1；sanity 6 PASS；episode 抽到 25 sp + 75 qry；active_global_classes 是 5 个不同的 global class idx。

- [ ] **Step 2.5**：commit

```bash
git add analysis/diagnose_maha_coop_lora.py
git commit -m "feat(analysis): pool split + episode sampling (mirrors Step 6)"
```

### Task 3：复制精简 model code（决策 2 + 决策 4）

**Covers:** §二 (复用), §四 (特征提取)

**Files:**
- Modify: `analysis/diagnose_maha_coop_lora.py` (新增 ~350 行)

- [ ] **Step 3.1**：复制精简 `load_clip_to_cpu(backbone)`（直接抄 `coop_lora_trainer.py:38-53`）

- [ ] **Step 3.2**：复制精简 `TextEncoder(clip_model)`，forward 中：
  ```python
  x = prompts + self.positional_embedding.type(self.dtype)
  x = x.permute(1, 0, 2)
  x = self.transformer(x)  # params=None 走 clip/model.py:279 dummy
  x = x.permute(1, 0, 2)
  x = self.ln_final(x).type(self.dtype)
  x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
  return x
  ```
  不写 12-block 列表。

- [ ] **Step 3.3**：复制精简 `PromptLearner`（抄 `coop_lora_trainer.py:162-285`，去掉所有 vpt / txt2visual_proj / v_proj 分支，只保留 `ctx + classnames + EOS` 的标准 CoOp 路径）

- [ ] **Step 3.4**：复制精简 `CustomCLIP`（`coop_lora_trainer.py:287-436`），forward 中：
  - 删 TCE 分支 (line 338-372)
  - 删 margin_sharpen 分支 (line 374-388)
  - 删 anchor_delta 分支 (line 333-336)
  - 删 sp_img 分支 (line 319-327, 424-425)
  - 删 `cross_w` 注释 (line 416-422)
  - 删 token_logits 分支 (line 427-435)
  - 删 `self.training` 注释 (line 389-408)
  - 保留 `logit_scale = 4 if n_shot==5 else 2` 硬编码
  - image_encoder 和 text_encoder 都传 `params=None`（走 `clip/model.py` 的 dummy 分支）

- [ ] **Step 3.5**：自检

```bash
cd /media/data2/fbh/clip-baseline
/media/data1/miniconda3/envs/lkr2/bin/python -c "
import sys; sys.path.insert(0, 'analysis')
import torch
from diagnose_maha_coop_lora import (load_clip_to_cpu, TextEncoder, PromptLearner, CustomCLIP)
from clip.simple_tokenizer import SimpleTokenizer
# 注: args 必须有 backbone/n_ctx/ctx_init/n_shot
class _A: backbone='ViT-B-16'; n_ctx=4; ctx_init='a photo of a'; n_shot=5
args = _A()
clip_model = load_clip_to_cpu(args.backbone)
classnames = ['melanoma', 'nevus', 'BCC', 'AK', 'BK', 'DF', 'VL']
prompt_learner = PromptLearner(args, classnames, clip_model)
print('  prompt_learner.tokenized_prompts:', prompt_learner.tokenized_prompts.shape)
print('  ctx:', prompt_learner.ctx.shape)
" 2>&1 | head -30
```

Expected: tokenized_prompts shape `[7, 77]`，ctx shape `[7, 4, 512]`（n_ctx=4 × 512-d）。**若失败**，逐行 trace `clip/model.py:ResidualAttentionBlock.forward(x, is_visual, params=None)`，确认 dummy 分支不抛异常。

- [ ] **Step 3.6**：commit

```bash
git add analysis/diagnose_maha_coop_lora.py
git commit -m "feat(analysis): copy slim CoOp model (TextEncoder, PromptLearner, CustomCLIP)"
```

### Task 4：per-episode finetune loop

**Covers:** §二 (复用 finetune 逻辑), §四 (5-shot 适配)

**Files:**
- Modify: `analysis/diagnose_maha_coop_lora.py` (新增 ~150 行)

- [ ] **Step 4.1**：写 `build_coop_lora_model(args, classnames, device='cuda')`，返回 `(model, optimizer_coop, optimizer_lora)`：
  1. `clip_model = load_clip_to_cpu(args.backbone)`
  2. `apply_lora(args, clip_model)`（从 `loralib.utils`）
  3. `model = CustomCLIP(args, classnames, clip_model, params=None).to(device)`
  4. 冻结 image encoder + text encoder + logit_scale 的参数（保留 `prompt_learner` 和 LoRA 层的 grad）
  5. `optimizer_lora = AdamW(get_lora_parameters(model), lr=args.lora_lr)`
  6. `optimizer_coop = SGD([p for n,p in model.named_parameters() if 'prompt_learner' in n], lr=args.coop_lr, momentum=0.9, weight_decay=5e-4)`

- [ ] **Step 4.2**：写 `finetune_on_support(model, support_images[25,3,224,224], support_labels[25], n_epoch, optimizer_coop, optimizer_lora, device)`：
  1. 循环 n_epoch 次：
     - 拼接 `image = support_images.cuda()`，`text = model.prompt_learner()`
     - `logits = 4 * image_features @ text_features.t()`（logit_scale hardcoded）
     - `loss = CrossEntropy(logits, support_labels.cuda())`
     - `optimizer_lora.zero_grad(); optimizer_coop.zero_grad(); loss.backward(); opt.step()`
  2. 完成后 `model.eval()`，冻结所有梯度

  **必须 100% 复刻 `coop_lora_trainer.py:2757-2963` 的训练循环**（细节：logit_scale=4、batch_size=9999、CrossEntropy、SGD momentum=0.9、weight_decay=5e-4、AdamW default betas）

- [ ] **Step 4.3**：自检（1 episode，5-shot ISIC，不调 GPU 加载权重只调结构）

```bash
cd /media/data2/fbh/clip-baseline
/media/data1/miniconda3/envs/lkr2/bin/python -c "
import sys; sys.path.insert(0, 'analysis')
import torch
from diagnose_maha_coop_lora import (parse_args, build_coop_lora_model, finetune_on_support)
args = parse_args()
classnames = ['Melanoma', 'Melanocytic Nevus', 'BCC', 'AK', 'BK', 'DF', 'VL']
model, opt_c, opt_l = build_coop_lora_model(args, classnames, device='cpu')
n_params_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_params_total = sum(p.numel() for p in model.parameters())
print(f'  trainable / total: {n_params_trainable} / {n_params_total}')
print(f'  trainable ratio: {n_params_trainable/n_params_total*100:.2f}%')
" 2>&1 | tail -10
```

Expected: trainable params ~3-5M（LoRA r=4: 12 layers × 3 adapters × 4×512 + 12×4×512 = ~50K；CoOp ctx: 4×512 = 2K；总约 ~52K，远小于 ViT-B 的 86M）。打印比率 ~0.05%。

- [ ] **Step 4.4**：commit

```bash
git add analysis/diagnose_maha_coop_lora.py
git commit -m "feat(analysis): per-episode finetune loop (mirrors coop_lora_trainer.py)"
```

### Task 5：特征提取器（frozen model）

**Covers:** §四 (特征提取)

**Files:**
- Modify: `analysis/diagnose_maha_coop_lora.py` (新增 ~80 行)

- [ ] **Step 5.1**：写 `@torch.no_grad() def extract_image_cls(model, image_loader, device)`：
  - 一次 batch 走 `model.image_encoder(x, params=None)`（走 dummy 分支，输出 `[B, 512]`，post-projection）
  - 拼成 `[N, 512]` 的 raw tensor
  - 同时返回 L2-normalized 版本

- [ ] **Step 5.2**：写 `@torch.no_grad() def extract_text_prototypes(model)`：
  - `prompts = model.prompt_learner()` → `[n_cls, 77, 512]`
  - `text = model.text_encoder(prompts, model.prompt_learner.tokenized_prompts, params=None)` → `[n_cls, 512]`
  - 返回 raw + L2-normed
  - 打印 `text_features norm stats`（确认不是 NaN/0）

- [ ] **Step 5.3**：写 `def get_image_loader(paths, transform, batch_size=64, num_workers=2)`：
  - 用 `torch.utils.data.DataLoader` + `torch.utils.data.Dataset` 包装
  - 支持 prefetch

- [ ] **Step 5.4**：自检（必须跑 GPU）—— Step 1 of spec §十三

```bash
cd /media/data2/fbh/clip-baseline
/media/data1/miniconda3/envs/lkr2/bin/python analysis/diagnose_maha_coop_lora.py \
  --quick_text_baseline --seeds 1 --dataset ISIC \
  --data_path /media/data2/fbh/cdfsl_dataset/ \
  --output_dir /tmp/quick_baseline 2>&1 | tail -50
```

Expected: 完成 50 episodes，输出最终行 `Euro ... Test Acc = X.XX%`（spec §5.4 格式）。**对比 `coop_lora_trainer.py` 50-ep ISIC 报告的 ~51%**：偏差必须 ≤ 2pp（spec §九 sanity 9）。若失败：检查 prompt_learner init、logit_scale、classnames 顺序、CLIP weight 加载。

- [ ] **Step 5.5**：commit

```bash
git add analysis/diagnose_maha_coop_lora.py
git commit -m "feat(analysis): feature extractors + quick text-cosine baseline (~51% on ISIC)"
```

### Task 6：11 分类器 + sanity checks

**Covers:** §五 (11 方法), §九 (sanity 1-9)

**Files:**
- Modify: `analysis/diagnose_maha_coop_lora.py` (新增 ~400 行，照搬 Step 6)

- [ ] **Step 6.1**：照搬 `diagnose_maha_fixed_mean.py` 的 11 个分类器函数（`_diag_maha / _diag_qda / _diag_shared_maha / _diag_cosine / _diag_euclidean_norm / _diag_euclidean_raw / full_stat_*`）。**所有方法均**：
  - 输入 `image_features_raw [Q, 512]` 和 `image_features_norm [Q, 512]`
  - 输入 `prototypes [5, 512]`（raw + norm）
  - 输入 `covariances`（per-class diag 或 shared）
  - 输出 `score [Q, 5]` local index

- [ ] **Step 6.2**：写 `eval_all_methods(episode_dict, image_features_raw, image_features_norm, support_features_raw, support_features_norm, oracle_pool_features_raw, oracle_pool_features_norm, beta_logdet_values)`：
  - 算 `mu_support_c`（per-class 5-shot mean）
  - 算 `var_support_c`（per-class 5-shot diag cov）
  - 算 `mu_oracle_c`（per-class oracle pool mean）
  - 算 `var_oracle_c`（per-class oracle pool diag cov, **围绕 mu_oracle_c**，决策 §七）
  - 算 `var_shared`（pooled within-class: `(n_c * var_c).sum() / n_c.sum()`，**不**混入类间均值差）
  - 跑 11 个分类器 + 5 个 beta_logdet 值的 QDA
  - 返回 `results: dict[method_name -> {'preds': [Q], 'score': [Q, 5], 'acc': float}]`

- [ ] **Step 6.3**：写 6 个 sanity checks（spec §九）：
  1. `sanity_random_acc`：random classifier ≈ 20%
  2. `sanity_oracle_label_acc`：用真实 label 强制选 → 100%
  3. `sanity_score_shape`：score shape = `[N_query, 5]`
  4. `sanity_local_global_match`：local/global acc 一致
  5. `sanity_cosine_eq_unit_euc`：cosine_norm 与 unit-Euclidean 预测一致 ≥ 99.9%
  6. `sanity_prototype_identity`：prototype 与 active class order 一致
  + **sanity 7**：active class order = `active_global_classes`
  + **sanity 8**：CoOp text prototype 顺序 = `BUILTIN_CLASSNAMES` 顺序
  + **sanity 9**：text-cosine 与原 ~51% 误差 ≤ 2pp

- [ ] **Step 6.4**：自检（20-episode smoke，**必须全 9 个 sanity PASS**）

```bash
cd /media/data2/fbh/clip-baseline
/media/data1/miniconda3/envs/lkr2/bin/python analysis/diagnose_maha_coop_lora.py \
  --smoke --seeds 1 --dataset ISIC \
  --data_path /media/data2/fbh/cdfsl_dataset/ \
  --output_dir /tmp/smoke 2>&1 | tail -80
```

Expected: 9/9 sanity PASS；text-cosine 接近 ~51%（偏差 ≤ 2pp）；其他方法输出有差异（不是全部退化到 20%）。**任一 sanity FAIL → 停止，排查**。

- [ ] **Step 6.5**：commit

```bash
git add analysis/diagnose_maha_coop_lora.py
git commit -m "feat(analysis): 11 classifier methods + 9 sanity checks (smoke PASS)"
```

### Task 7：episode 主循环 + 统计收集

**Covers:** §三 (episodes), §六 (控制变量), §十 (结果)

**Files:**
- Modify: `analysis/diagnose_maha_coop_lora.py` (新增 ~200 行)

- [ ] **Step 7.1**：写 `run_one_episode(seed, episode_id, args, idx_by_class, oracle_pool, eval_pool, model_cache_dir)`：
  1. `ep = sample_episode(eval_pool, idx_by_class, args.n_way, args.n_shot, args.n_query, seed, episode_id)`
  2. `model, opt_c, opt_l = build_coop_lora_model(args, ep['active_global_classes'], device='cuda')`
  3. `finetune_on_support(model, support_images, support_labels, args.finetune_epoch, opt_c, opt_l)`
  4. `image_raw, image_norm = extract_image_cls(model, query_loader)`
  5. `sp_raw, sp_norm = extract_image_cls(model, support_loader)`
  6. `oracle_raw, oracle_norm = extract_image_cls(model, oracle_loader)`
  7. `text_raw, text_norm = extract_text_prototypes(model)`
  8. `results = eval_all_methods(ep, image_raw, image_norm, sp_raw, sp_norm, oracle_raw, oracle_norm, args.beta_logdet_values)`
  9. 返回 `results` + 8 元 `ep` dict
  10. **强制不调用 optimizer.step()** 在 extraction 阶段

- [ ] **Step 7.2**：写 `run_seed(seed, args, idx_by_class, oracle_pool, eval_pool)`：
  - 循环 `episode_id ∈ [0, args.n_episodes)`
  - 调用 `run_one_episode`
  - 收集 per-episode `results` + `ep` 到 list
  - 每 50 episode 打印 `seed {seed} iter {ep_id}/{n_episodes} : {method_name} Acc = {X.XX}%`
  - 返回 `seed_results: dict[method_name -> list[(episode_id, pred[Q], score[Q,5], qry_labels_local[Q])]]`

- [ ] **Step 7.3**：写 `run_all(args)`：
  - 加载 dataset、拆 pool
  - 循环 `seed ∈ seeds`
  - 调用 `run_seed`
  - 收集 cross-seed results
  - 调用 `save_results` + `generate_report`

- [ ] **Step 7.4**：自检（**5 episodes smoke**，确认能跑通完整循环）

```bash
cd /media/data2/fbh/clip-baseline
/media/data1/miniconda3/envs/lkr2/bin/python analysis/diagnose_maha_coop_lora.py \
  --smoke --seeds 1 --dataset ISIC --n_episodes 5 \
  --data_path /media/data2/fbh/cdfsl_dataset/ \
  --output_dir /tmp/quick_loop 2>&1 | tail -60
```

Expected: 5 episodes 全部跑完；每 episode 11 方法都有 acc；无 OOM / NaN / exception；CPU/GPU 资源合理释放。

- [ ] **Step 7.5**：commit

```bash
git add analysis/diagnose_maha_coop_lora.py
git commit -m "feat(analysis): episode loop + per-seed aggregation"
```

### Task 8：结果保存 + paired comparisons + aggregate

**Covers:** §十 (结果保存 + paired comparisons), §十 (报表结构)

**Files:**
- Modify: `analysis/diagnose_maha_coop_lora.py` (新增 ~200 行)

- [ ] **Step 8.1**：写 `save_results_json(args, all_seed_results, output_dir)`：
  - 输出 `ISIC_coop_lora_fixed_mean_seeds1_2_3_ep200.json`
  - 包含 per-seed 全部 per-episode 元数据（active_global_classes、preds、scores、qry_labels_local、oracle_features 摘要、sanity check 状态）

- [ ] **Step 8.2**：写 `save_results_csv(args, aggregated_results, output_dir)`：
  - 输出 `ISIC_coop_lora_fixed_mean_seeds1_2_3_ep200.csv`
  - 行 = method, 列 = seed1_acc / seed2_acc / seed3_acc / mean / std / ci95 / per_class acc × 7

- [ ] **Step 8.3**：写 `paired_comparison(all_seed_results, method_a, method_b)`：
  - 对每 seed 算 `n01`（A 错 B 对）、`n10`（A 对 B 错）
  - `McNemar p = binomtest(min(n01, n10), n01+n10, p=0.5, alternative='two-sided')`
  - 返回 `(delta_acc, n01, n10, p_value)`

- [ ] **Step 8.4**：照搬 Step 6 的 7 个关键 paired comparisons：
  1. `support_diag_maha` → `oracle_diag_maha`
  2. `support_shared_maha` → `oracle_shared_maha`
  3. `image_mean_cosine` → `oracle_diag_maha`
  4. `image_mean_cosine` → `oracle_diag_qda`
  5. `coop_lora_text_cosine` → `oracle_diag_maha`
  6. `coop_lora_text_cosine` → `oracle_diag_qda`
  7. `oracle_diag_maha` → `full_stat_maha`

- [ ] **Step 8.5**：自检（5 episodes + 3 seeds 完整 run，确认输出文件能生成）

```bash
cd /media/data2/fbh/clip-baseline
/media/data1/miniconda3/envs/lkr2/bin/python analysis/diagnose_maha_coop_lora.py \
  --seeds 1,2 --n_episodes 5 --dataset ISIC \
  --data_path /media/data2/fbh/cdfsl_dataset/ \
  --output_dir /tmp/test_output --out_tag test_5ep_2s
ls -la /tmp/test_output/
cat /tmp/test_output/ISIC_coop_lora_fixed_mean_test_5ep_2s.json | python -c "import json, sys; d=json.load(sys.stdin); print('keys:', list(d.keys())); print('per_seed:', list(d.get('per_seed', {}).keys()))"
```

Expected: 输出 3 个文件；JSON 有 `per_seed` / `methods` / `paired_comparisons` 三个顶层 key。

- [ ] **Step 8.6**：commit

```bash
git add analysis/diagnose_maha_coop_lora.py
git commit -m "feat(analysis): save results (json/csv) + paired comparisons"
```

### Task 9：报表生成（按 spec §十 结构）

**Covers:** §十 (报告结构 10 个章节)

**Files:**
- Modify: `analysis/diagnose_maha_coop_lora.py` (新增 ~250 行)

- [ ] **Step 9.1**：写 `generate_markdown_report(args, all_seed_results, aggregated, paired, qda_diag, output_path)`，按 spec 报告结构：
  1. **Configuration** — banner 复刻
  2. **Checkpoint verification** — 明确写出"无 saved checkpoint；per-episode 100-epoch finetune from CLIP+CoOp-init；feature 提取自 frozen model"
  3. **Data protocol** — oracle/eval pool 比例、seeds、n_episodes
  4. **Sanity checks** — 9 行表格（PASS/FAIL）
  5. **Main results** — 11 方法 × raw/norm acc 表
  6. **Paired comparisons** — 7 个 Δ + p-value
  7. **Text prototype vs image prototype** — 方法 A vs B 的对比段
  8. **Support covariance vs Oracle covariance** — D vs F、G vs G、shared vs class
  9. **QDA logdet diagnostics** — logdet/data 项均值/标准差 + 数量级比 + predicted class histogram + 单类塌缩标记
  10. **Upper bounds** — I/J/K
  11. **Conditional conclusions** — 按 spec §十二 的 A-F 情况给出条件化结论

- [ ] **Step 9.2**：自检（确认 markdown 结构完整）

```bash
cd /media/data2/fbh/clip-baseline
ls /tmp/test_output/*.md
head -50 /tmp/test_output/ISIC_coop_lora_fixed_mean_test_5ep_2s.md
```

Expected: markdown 文件有 11 个 `##` 章节标题；内容非空。

- [ ] **Step 9.3**：commit

```bash
git add analysis/diagnose_maha_coop_lora.py
git commit -m "feat(analysis): markdown report generator (10 sections per spec §十)"
```

### Task 10：服务器运行脚本 + 完整 ISIC run

**Covers:** §十三 (执行顺序第三步)

**Files:**
- Create: `analysis/coop_lora_diagnosis/run_diagnose_maha_coop_lora.sh`

- [ ] **Step 10.1**：写 `run_diagnose_maha_coop_lora.sh`：

```bash
#!/bin/bash
# Run CoOp+LoRA covariance diagnosis on LKR server
set -e
PY=/media/data1/miniconda3/envs/lkr2/bin/python
ROOT=/media/data2/fbh/clip-baseline
cd $ROOT
mkdir -p $ROOT/analysis/coop_lora_diagnosis

# 1. Quick text-cosine baseline (1 seed, 50 ep) — must match ~51%
$PY -u analysis/diagnose_maha_coop_lora.py \
  --quick_text_baseline --seeds 1 --n_episodes 50 \
  --dataset ISIC --data_path /media/data2/fbh/cdfsl_dataset/ \
  --output_dir $ROOT/analysis/coop_lora_diagnosis/ \
  --out_tag quick_text_baseline_50ep 2>&1 | tee $ROOT/analysis/coop_lora_diagnosis/quick_text_baseline.log

# 2. Smoke test (20 ep, 1 seed, all 11 methods, 9 sanity checks)
$PY -u analysis/diagnose_maha_coop_lora.py \
  --smoke --seeds 1 \
  --dataset ISIC --data_path /media/data2/fbh/cdfsl_dataset/ \
  --output_dir $ROOT/analysis/coop_lora_diagnosis/ \
  --out_tag smoke_20ep 2>&1 | tee $ROOT/analysis/coop_lora_diagnosis/smoke.log

# 3. Full ISIC run (3 seeds, 200 ep)
$PY -u analysis/diagnose_maha_coop_lora.py \
  --seeds 1,2,3 --n_episodes 200 \
  --dataset ISIC --data_path /media/data2/fbh/cdfsl_dataset/ \
  --output_dir $ROOT/analysis/coop_lora_diagnosis/ \
  --out_tag seeds1_2_3_ep200 2>&1 | tee $ROOT/analysis/coop_lora_diagnosis/full_run.log
```

- [ ] **Step 10.2**：chmod +x，**先跑 Step 1 + Step 2**（quick + smoke）验证；smoke 全 PASS 后再跑 Step 3

```bash
chmod +x analysis/coop_lora_diagnosis/run_diagnose_maha_coop_lora.sh
nohup bash analysis/coop_lora_diagnosis/run_diagnose_maha_coop_lora.sh > analysis/coop_lora_diagnosis/nohup.log 2>&1 &
echo $! > analysis/coop_lora_diagnosis/run.pid
```

- [ ] **Step 10.3**：监控 — 用 `tail -f analysis/coop_lora_diagnosis/full_run.log` 跟踪；每 30 分钟看一次进度

- [ ] **Step 10.4**：完成后 commit 报告

```bash
git add analysis/coop_lora_diagnosis/
git commit -m "results: CoOp+LoRA covariance diagnosis on ISIC (3 seeds × 200 ep, 11 methods)"
```

---

## Self-Review

**1. Spec coverage**:
- §一 (5 个研究问题) — Task 9 §Conditional conclusions 覆盖
- §二 (checkpoint + 启动 banner) — Task 1 + Task 5 覆盖
- §三 (数据协议) — Task 2 + Task 7 覆盖
- §四 (特征提取) — Task 4 + Task 5 覆盖
- §五 (11 方法) — Task 6 覆盖
- §六 (控制变量) — Task 6 注释 + Task 9 章节 6/7 覆盖
- §七 (统计量公式) — Task 6 步骤 6.2 覆盖（`var_shared` 公式明确写出）
- §八 (QDA 数值稳定性) — Task 6 步骤 6.2 + Task 9 章节 9 覆盖
- §九 (9 个 sanity checks) — Task 6 步骤 6.3 覆盖
- §十 (结果输出 11 章节) — Task 8 + Task 9 覆盖
- §十一 (保存) — Task 8 + Task 9 覆盖
- §十二 (结论规则 A-F) — Task 9 §Conditional conclusions 覆盖
- §十三 (执行顺序 4 步) — Task 10 覆盖
- §十四 (最终回复格式 8 段) — 在最终消息中由模型产出（不是 plan 的内容）

**2. Placeholder 扫描**：无 "TBD" / "TODO" / "implement later"；所有代码段都完整。

**3. 类型一致性**：`mu_support_c / var_support_c / mu_oracle_c / var_oracle_c / var_shared` 命名贯穿 Task 6/7/8/9 一致。`active_global_classes / support_labels_local / query_labels_local` 命名贯穿 Task 2/6/7 一致。
