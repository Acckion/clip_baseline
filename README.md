# clip-baseline

CDFSL（跨域小样本学习）研究仓库，基于 CLIP ViT-B/16 + CoOp + LoRA。Baseline 方法在 4 个目标域（ISIC、CropDiseases、EuroSAT、ChestX）的 5-shot 准确率：50.99 / 97.28 / 92.94 / 25.01。

> 详细背景、目录结构、开发规范、跑实验命令见 **`AGENTS.md`**。本文档只放最少必要的入口信息。

## 跑 Baseline 5-shot 评测

服务器 LKR 上：

```bash
PY=/media/data1/miniconda3/envs/lkr2/bin/python
$PY -u coop_lora_trainer.py -dataset EuroSAT \
    -data_path /media/data2/fbh/cdfsl_dataset/ \
    -n_shot 5 -total_epoch 100
```

数据集名替换为 `ISIC` / `CropDiseases` / `ChestX` 即可。其他细节（多 GPU、结果查看、参数说明）见 `AGENTS.md §5`。

## 当前主战场

- `tir_coop_lora_trainer.py`：TIR + CoOp + LoRA 新方法
- `TIR_DEV_GUIDE.md`：TIR 改造的 step-by-step 开发指南
- `paper.txt`：TIR 论文原文
- `analysis/`：诊断实验（Fisher 协方差、Mahalanobis、oracle margin 等）

## 重要约定

- **不动 baseline 文件**（`coop_lora_trainer.py`、`clip/`、`loralib/layers.py` 稳定接口）
- 新方法以 `tir_*.py` / `analysis/` 形式扩展
- 实验日志统一写 `output/log/{Dataset}/{method}/{timestamp}.txt`
- fp16 + autocast（详见 `AGENTS.md §7`）
