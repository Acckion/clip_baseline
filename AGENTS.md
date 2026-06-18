# AGENTS.md — clip-baseline 协作指南

本文件是给后续接手本代码库的 Agent（Kilo 或其他 AI 编程助手）阅读的"上手地图"。
请在开始任何探索 / 修改 / 跑实验之前通读一遍。

---

## 1. 项目背景

- **研究课题**：基于视觉语言模型的跨域小样本学习（Cross-Domain Few-Shot Learning, CDFSL）
- **Baseline 方法**：CoOp + LoRA（在 CLIP ViT-B/16 上同时做 Prompt Learning 与低秩适配）
- **当前阶段**：在 Baseline 之上探索新方法（重点：`tir_coop_lora_trainer.py` 中的 TIR 模块）以提升跨域性能
- **参考论文**：`paper.txt` 中存放了 TIR 论文（"TIR: Addressing Exacerbated Attention Sink for Source-Free Cross-Domain Few-Shot Learning"）
- **开发文档**：`TIR_DEV_GUIDE.md` 是当前 TIR 改造的 step-by-step 指南

### 1.1 Baseline 性能（5-shot, ViT-B/16）

| 数据集 | Acc | 类别数 | 域 |
|--------|-----|--------|-----|
| ISIC (ISIC2018) | **50.99%** | 7 | 医学影像（皮肤癌） |
| CropDisease | **97.28%** | 38 | 农业（植物病害） |
| ChestX | **25.01%** | 7 | 医学影像（X 光） |
| EuroSAT | **92.94%** | 10 | 遥感（卫星图） |
| **平均** | **66.55%** | – | – |

数据点：在 server 上跑 `coop_lora_trainer.py`（无 ckpt 加载，即 zero-shot 风格的 5-way few-shot 评测），每个数据集 400 episodes。

---

## 2. 硬件 & 环境

### 2.1 本地（Mac 笔记本）
- **路径**：`/Users/acckion/Dev/clip-baseline`
- **用途**：阅读 / 编写 / 改代码、做轻量语法检查
- **不能跑训练**：本地没有 CUDA，训练/测试一律在服务器上跑
- **同步方式**：通过 `git` push/pull 同步到 LKR（见 §3）

### 2.2 服务器 LKR（SSH）
- **登录**：`ssh lkr@LKR`
- **工作目录**：`/media/data2/fbh/clip-baseline`（与本地同名）
- **Conda 环境**：`lkr2`（位于 `/media/data1/miniconda3/envs/lkr2/`）
  - Python + PyTorch 2.5.1 + CUDA 12.1 已配好
  - **激活**：`/media/data1/miniconda3/envs/lkr2/bin/python ...`（`conda` 不在 PATH，必须用绝对路径或先 `source /home/sfr/code/miniconda3/etc/profile.d/conda.sh`）
- **GPU**：4 × RTX 3090（24 GB 显存），用 `nvidia-smi` 查看空闲
- **数据 & 权重**：`/media/data2/fbh/` 下分多个目录（见 §4）

### 2.3 一行工作流
```bash
# 1) 本地改完代码 → push
git -C /Users/acckion/Dev/clip-baseline add -A && git commit -m "..." && git push

# 2) 服务器上拉
ssh lkr@LKR 'cd /media/data2/fbh/clip-baseline && git pull'

# 3) 服务器上跑实验
ssh lkr@LKR 'cd /media/data2/fbh/clip-baseline && /media/data1/miniconda3/envs/lkr2/bin/python -u SCRIPT.py ARGS...'
```

---

## 3. 代码库结构

```
/Users/acckion/Dev/clip-baseline
├── coop_lora_trainer.py          # ⭐ BASELINE：CoOp + LoRA 测试入口
├── coop_trainer.py               # 仅 CoOp 的旧版
├── lora_trainer.py               # 仅 LoRA 的旧版
├── tir_coop_lora_trainer.py      # ⭐ 当前主战场：TIR + CoOp + LoRA
├── tir_clip_lora_trainer.py      # TIR + CLIP + LoRA（上一代实验）
├── tir_lora_trainer.py           # TIR + LoRA
├── tir_module.py                 # TIR 模块定义
├── network_train_coop_lora.py    # 源域（miniImagenet）预训练入口
├── network_test_coop_lora.py     # 另一种测试入口（一次性 extract feature 后评测，目前未使用）
├── options/                      # 各 trainer 专用的 argparse
│   ├── options_coop_lora.py          # 测试/微调参数 ⭐
│   ├── options_source_train_coop_lora.py  # 源域训练参数
│   ├── options_coop.py
│   └── options_clip_lora.py
├── data/                         # 数据加载
│   ├── datamgr.py                # SimpleDataManager / SetDataManager
│   ├── dataset.py                # SimpleDataset / SetDataset / EpisodicBatchSampler
│   ├── additional_transforms.py
│   └── augmix_ops.py
├── clip/                         # ⛔ 原始 OpenAI CLIP（绝对不要改）
│   ├── clip.py
│   ├── model.py
│   └── simple_tokenizer.py
├── loralib/                      # 自定义 LoRA 实现（已被本项目魔改）
│   ├── layers.py                 # 包含 apply_lora / MultiheadAttention with LoRA
│   ├── lora_utils.py
│   ├── coop_lora_utils.py
│   └── easymultiheadattention.py
├── methods/
│   └── metric_base_clip.py       # MetaCLIP：few-shot 评估的元学习包装
├── output/                       # 日志 & checkpoint 目录
│   ├── log/{Dataset}/{method}/{timestamp}.txt
│   └── checkpoints/...
├── find_name.py / find_name_novel.py   # miniImagenet 类别名
├── imagenet_class_index.json     # 1000 类 ImageNet 标签
├── utils.py / lora_utils.py / optimizer.py
├── TIR_DEV_GUIDE.md              # ⭐ TIR 开发的 step-by-step 指南
├── paper.txt                     # TIR 论文原文
└── 实验记录_2026-05-18.md        # 服务器上的实验日志（仅 LKR 上有）
```

### 3.1 绝对不要修改的文件
- `clip/clip.py`、`clip/model.py`（原始 OpenAI CLIP）
- `coop_lora_trainer.py`（Baseline 文件，仅供对照，不允许破坏）
- `options/options_coop_lora.py` 中已稳定的字段（可加新字段，不要改默认值）
- `loralib/layers.py` 中已稳定的 LoRA 计算（接口是稳定的；新功能通过新 class 注入）

新增功能应**新建 trainer 文件**（如 `tir_coop_lora_trainer.py`），不要污染 baseline。

---

## 4. LKR 服务器目录速查

```
/media/data2/fbh/
├── clip-baseline/        # 本代码库（git 仓库）
├── cdfsl_dataset/        # 评测数据集（已就绪，无需重新下载）
│   ├── ISIC/             # 7 类皮肤病，注意 ⚠ 文件夹叫 ISIC，不是 ISIC2018
│   ├── ISIC2018/         # 与 ISIC 内容相同，代码里用 "ISIC"
│   ├── ChestX/           # 7 类 X 光
│   ├── CropDiseases/     # 38 类植物病害
│   └── EuroSAT/          # 10 类遥感
│       └── novel.json    # ⭐ 测试 episode 列表（test split 走这个）
├── datasets/imagenet/    # 仅供源域预训练用（与本项目 few-shot 测试无关）
├── downloads/            # 原始下载的压缩包 / 解压源，可忽略
├── EuroSAT.tar.gz        # 原始压缩包
├── CovCLIP/              # 别人的相关项目（参考用，不修改）
├── p0/                   # 别人的项目
└── .claude/              # LKR 用户自己的工具配置
```

**关键事实**：
- 测试时使用 `{dataset}/novel.json` 作为 episode 划分（`split=novel`）
- 数据集 `summary.json` 包含类别映射
- ISIC 和 ISIC2018 是同一份数据；**测试时 `-dataset ISIC`**（不是 `ISIC2018`），见 `coop_lora_trainer.py:505` 和 `network_test_coop_lora.py:262`
- 其他三个数据集的 `-dataset` 名：`CropDiseases`、`EuroSAT`、`ChestX`

---

## 5. 如何跑实验

### 5.1 Baseline（CoOp + LoRA，5-shot）
```bash
ssh lkr@LKR
cd /media/data2/fbh/clip-baseline
PY=/media/data1/miniconda3/envs/lkr2/bin/python

# 默认 100 epoch, 5-way 5-shot, 400 episodes
$PY -u coop_lora_trainer.py \
    -dataset EuroSAT \
    -data_path /media/data2/fbh/cdfsl_dataset/ \
    -n_shot 5 \
    -total_epoch 100

# 其他数据集只改 -dataset
$PY -u coop_lora_trainer.py -dataset ISIC         -data_path /media/data2/fbh/cdfsl_dataset/ -n_shot 5 -total_epoch 100
$PY -u coop_lora_trainer.py -dataset CropDiseases -data_path /media/data2/fbh/cdfsl_dataset/ -n_shot 5 -total_epoch 100
$PY -u coop_lora_trainer.py -dataset ChestX       -data_path /media/data2/fbh/cdfsl_dataset/ -n_shot 5 -total_epoch 100

# 1-shot：-n_shot 1（iter_num 自动 800）
# 快速冒烟：-total_epoch 10 -test_iter_num 20（如果 trainer 支持）
```

### 5.2 新方法（TIR + CoOp + LoRA，5-shot）
```bash
$PY -u tir_coop_lora_trainer.py \
    -dataset EuroSAT \
    -data_path /media/data2/fbh/cdfsl_dataset/ \
    -n_shot 5 \
    -total_epoch 100 \
    -score_mode margin
```

TIR 关键参数（`options/options_coop_lora.py` 中定义）：
| 参数 | 默认 | 说明 |
|------|------|------|
| `-score_mode` | `sum` | `sum` / `margin` / `margin_rank` / `margin_rank_v2` / `margin_tier` / `competition` |
| `-tir_alpha` | 3.0 | 重要 token 选择阈值 |
| `-tir_beta` | 0.5 | 权重惩罚强度 |
| `-tir_topk_ratio` | 0.3 | sum 模式 top-k 比例 |
| `-tir_layers` | 8 10 | 插入 TIR 的 ViT block 索引 |
| `-tir_temperature` | 1.0 | margin 缩放温度 |
| `-tir_weight_map` | `linear` | margin 模式权重映射：`linear` / `sigmoid` / `softplus` / `relu_norm` / `exp_norm` |
| `-tir_high_ratio` / `-tir_low_ratio` | 0.33 | margin_tier 模式高/低 tier 比例 |
| `-tir_competition_metric` | `dominant` | competition 模式指标 |
| `-tir_probe` | 0 | 1=输出 txt_margin / proto_margin / flip_rate 诊断 |

### 5.3 多 GPU 并行
服务器有 4 块 3090，可同时跑 4 个实验。示例模板：
```bash
# 4 个数据集并行
for ds in ISIC CropDiseases EuroSAT ChestX; do
  CUDA_VISIBLE_DEVICES=$idx /media/data1/miniconda3/envs/lkr2/bin/python -u tir_coop_lora_trainer.py \
    -dataset $ds -data_path /media/data2/fbh/cdfsl_dataset/ -n_shot 5 -total_epoch 100 &
done
wait
```

### 5.4 输出位置 & 怎么看结果
- **日志**：`output/log/{Dataset}/{method}/{YYYY-MM-DD HH:MM:SS}.txt`
  - `method` 取决于 trainer 内部写的目录名（baseline 写 `coop_lora`，新方法写 `tir_coop_lora`）
- **日志格式**（每 100 episode 打一次平均）：
  ```
  EuroSAT iteration 100/400 : Query Acc = 96.00, Avg Acc = 94.67% +- 1.85%
  ```
- **最终结果**（最后一行）：
  ```
  Euro 400 Test Acc = 92.94% +- 1.23%
  ```
  `dataset[:4]`：Euro / Crop / ISIC / Ches。
- **实时跟踪**：`ssh lkr@LKR 'tail -f /media/data2/fbh/clip-baseline/output/log/EuroSAT/coop_lora/<latest>.txt'`
- **找最新日志**：
  ```bash
  ls -t /media/data2/fbh/clip-baseline/output/log/EuroSAT/tir_coop_lora/ | head -1
  ```

### 5.5 评估指标说明
- **5-way 5-shot**：每个 episode 抽 5 个类，每类 5 张 support + 15 张 query
- **iter_num = 400**（5-shot）或 **800**（1-shot）
- 最终 Acc 为 400/800 episode 的均值，置信区间 = `1.96 * std / sqrt(N)`
- 评价"超过 baseline"的标准是看均值 ± 1.96σ 区间是否稳定高于 baseline

---

## 6. 关键代码地图（按"想做什么"索引）

| 我想做什么 | 看哪里 |
|------------|--------|
| 理解 baseline 测试流程 | `coop_lora_trainer.py:386-747`（`finetune` 函数 + main） |
| 加新的 score_mode | `tir_coop_lora_trainer.py:32-`（`TIRModule`） |
| 加新的命令行参数 | `options/options_coop_lora.py`（不影响 baseline 的话，append 即可） |
| 改数据预处理 | `data/datamgr.py:11-46`（`TransformLoader`） |
| 改 episode 采样 | `data/dataset.py`（`SetDataset` / `EpisodicBatchSampler`） |
| 改 few-shot 评估逻辑 | `methods/metric_base_clip.py`（`MetaCLIP`） |
| 跑消融实验 | 改 `tir_layers` / `tir_alpha` / `tir_beta` 即可，不用动代码 |
| 调 logit_scale | `coop_lora_trainer.py:353`（`logit_scale = 4 if n_shot == 5 else 2`） |
| 加载预训练 checkpoint | `-ckp_path` 参数；非 None 时会从 `state` dict 加载（注意 key 前缀） |
| 查"easy tokens / sink tokens"概念 | `paper.txt` 中的可视化分析 |

---

## 7. 开发规范（基于既有约定）

1. **Baseline 不动**：所有新方法以 `tir_*.py` / 自建新文件形式扩展
2. **参数加在末尾**：往 `options_coop_lora.py` 加新 flag 时给默认值，不破坏已有命令
3. **日志统一路径**：`output/log/{Dataset}/{method_short_name}/{timestamp}.txt`
4. **方法简称**：实验中常用简称 `coop_lora`（baseline）、`tir_coop_lora`（本文方法）、`tir_lora`（ablation）
5. **dtype 一律 fp16**：所有 trainer 内部都 `param.type(torch.float16)` + `torch.amp.autocast(fp16)`，新增模块务必保持一致
6. **GPU 0 默认**：单进程训练默认用 GPU 0（`coop_lora_trainer.py` 不显式指定，全靠 `CUDA_VISIBLE_DEVICES` 控制）
7. **类别名硬编码**：每个 trainer 内部都有一份 `label_names` 字典（CropDiseases 38 类等），新增方法需 copy 一份
8. **不要清理旧日志**：服务器上 `output/log/` 累积了大量历史实验（≥ 200 个文件），是有意保留的，方便回溯

---

## 8. 常见坑

1. **`conda: command not found`**：直接用绝对路径 `/media/data1/miniconda3/envs/lkr2/bin/python`
2. **路径中的空格 / 中文**：从 Finder 复制路径时可能带这些，先 `ls` 确认
3. **`-test_iter_num` 参数**：`coop_lora_trainer.py` 不支持；`tir_coop_lora_trainer.py` 支持
4. **ISIC vs ISIC2018**：测试时一定用 `-dataset ISIC`（代码里写死）
5. **logit_scale**：硬编码 `4 if n_shot==5 else 2`，不要被 `clip_model.logit_scale` 误导
6. **prompt_learner.token_***：加载 ckpt 时**不能**覆盖这些 buffer（见 `network_test_coop_lora.py:130`），否则会丢失类别名信息
7. **CLIP 模型首次运行会下载**：若服务器断网，`load_clip_to_cpu` 会失败；用 `HF_HOME` 或先 wget 到 `~/.cache/clip/`
8. **GPU 显存**：3090 24G 够跑，但不要在同一个 GPU 上同时跑两个进程（OOM 风险）

---

## 9. 当前在做的事（TIR 改造）

主战场文件：`tir_coop_lora_trainer.py`（1177 行）。

工作流（详见 `TIR_DEV_GUIDE.md`）：
1. 尝试多种 `score_mode`（`sum` → `margin` → `margin_rank` → ...）
2. 调 `tir_alpha` / `tir_beta` / `tir_layers`
3. 在 4 个数据集上验证 5-shot 准确率
4. 目标：稳定超过 baseline（ISIC 50.99 / Crop 97.28 / Chest 25.01 / Euro 92.94）
5. 实验记录写在 `实验记录_2026-05-18.md`（仅 LKR 上有）

### 已知观察
- EuroSAT（92.94%）和 CropDisease（97.28%）已接近上限，提升空间小
- ChestX（25.01%）和 ISIC（50.99%）是主要突破点
- TIR 对"easy tokens / sink tokens"的抑制对**复杂背景 / 多目标**场景帮助更大

### Fisher 协方差校准 Margin（2026-06-16，NO-GO）
- **方法**：per-class-pair Fisher directional margin M_ab = ‖μ_a − μ_b‖ / √(u^T (Σ_a + Σ_b) u)
- **离线诊断**（ISIC 20 ep，Oracle 协方差）：D1=−0.149, **D2=0.394（反相关）**, D3=0.000, D5=0.889 → 1/4 pass → NO-GO
- **D2 历史 bug**（22:00 发现）：原版 `y_true=-errs` 永远 ≤0 导致 pos 永远为空 → AUC 永远 0.5；修复后真实值 0.394
- **Phase 2 仍执行**（用户坚持）：ISIC 100 ep × 50 iter，S3=48.48%, S4=48.53%，均比 baseline 50.99% 低 ~2.5pp
- **诊断脚本**：`analysis/diagnose_fisher_calibrated_margin.py`（可复用）
- **报告**：`analysis/fisher_calibrated_diag/ISIC_seed1_ep20_epoch100.{json,md}` + `VERDICT.md`
- **结论**：M_ab 方向反转（越大越难分），与 `oracle_margin_conclusion.md` (2026-06-16) 一致

---

## 10. 修改前的 3 问

每次准备改代码前先问自己：
1. 这个改动会不会影响 baseline 性能？**会 → 复制成新文件**
2. 有没有现成的 flag 就能调？**有 → 改命令行参数**
3. 这个修改能不能在小数据集（如 EuroSAT）上快速验证？**不能 → 先设计一个冒烟测试**

实验为本，代码为辅；不清楚先看 `paper.txt` 和 `TIR_DEV_GUIDE.md`。

---

## 11. 已结案实验（archived 2026-06-18）

| 实验 | 结论 | 归档位置 | 报告 |
|------|------|---------|------|
| Fisher calibrated margin | NO-GO | `analysis/_archive/2026-06-16-fisher-no-go/` | `analysis/oracle_margin_conclusion.md`、`analysis/fisher_calibrated_diag/ISIC_seed1_ep20_epoch100.md` |
| codex/competitive-token-v2..v10 | 9 个分支已超 1 个月 | git tag `archive/codex-competitive-token-snapshot-20260519` | — |
| codex/cls-patch-analysis, codex/new-attempts | 1 个月前实验 | git tag `archive/codex-cls-patch-analysis-20260518`、`archive/codex-new-attempts-20260519` | — |
| margin-test, margin-test-v2 | 已被 margin-test-clean 取代 | git tag `archive/margin-test-20260520`、`archive/margin-test-v2-20260520` | — |

**还原指引**：在 `clip-baseline-backup/` 中可找到所有删除前的状态（创建于 2026-06-18）。被移动到 `analysis/_archive/` 的 trainer 仍可单独跑。归档 tag 可用 `git branch <name> archive/<tag-name>` 重建分支。

### coop_lora_trainer.py 还原（2026-06-18）

`margin-test-clean` 分支上的 `coop_lora_trainer.py` 包含 7 处未解决的合并冲突标记（line 446/2215/2466/2667/2833/3214/3456），源自 2026-06-15 commit `cdc3b74`。冲突把 747 行 main 干净 baseline 与 2945 行 margin-test-clean 实验诊断代码（margin_mahalanobis、top4_da、CLS+patch mean、rw_cpac、TCE）分开了。

**本次决定**：恢复 `main` 的 747 行干净版本（commit `ae53d0e` 之后追加一个 commit）。理由：AGENTS.md §3.1 规定不改 baseline；2945 行的诊断代码价值已由 `analysis/` 下的脚本覆盖。

**rw_cpac.py / margin_sharpen.py 源文件丢失**：`coop_lora_trainer.py` 中 import 这两个模块，但 `.py` 源文件从未被 commit。仅 `clip-baseline-backup/__pycache__/rw_cpac.cpython-{39,310}.pyc` 和 `margin_sharpen.cpython-{39,310}.pyc` 残留（uncompyle6/decompyle3 都无法反编译 Python 3.9+ 的 pyc）。`output/rw_cpac/` 和 `output/margin_sharpen/` 下的 CSV 是仅有的参考。**计划以后重新实现**。
