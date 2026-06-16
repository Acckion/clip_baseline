#!/bin/bash
# CoOp+LoRA covariance diagnosis — full run on LKR server
# 4-GPU parallel: each GPU runs 1 seed × 200 episodes
set -e

PY=/media/data1/miniconda3/envs/lkr2/bin/python
ROOT=/media/data2/fbh/clip-baseline
OUT=$ROOT/analysis/coop_lora_diagnosis
mkdir -p $OUT

cd $ROOT
export PYTHONUNBUFFERED=1

# Common args
DATASET=ISIC
DATA=/media/data2/fbh/cdfsl_dataset/
N_EP=200
TAG=seeds1_2_3_ep200

# Step 1: quick text baseline (1 seed, 5 ep) — verify ~51% reproduction
echo "===== STEP 1: quick text baseline ====="
$PY -u analysis/diagnose_maha_coop_lora.py \
  --quick_text_baseline --seeds 1 --n_episodes 5 \
  --dataset $DATASET --data_path $DATA \
  --output_dir $OUT --out_tag quick_text_baseline_5ep \
  2>&1 | tee $OUT/quick_text_baseline.log

# Step 2: 4-GPU parallel full run (1 seed per GPU)
echo "===== STEP 2: 4-GPU parallel (seeds 1,2,3,4) ====="
for SEED in 1 2 3 4; do
  GPU_IDX=$((SEED - 1))
  CUDA_VISIBLE_DEVICES=$GPU_IDX $PY -u analysis/diagnose_maha_coop_lora.py \
    --seeds $SEED --n_episodes $N_EP \
    --dataset $DATASET --data_path $DATA \
    --output_dir $OUT --out_tag seed${SEED}_ep${N_EP} \
    > $OUT/seed${SEED}.log 2>&1 &
  echo "  [launch] seed=$SEED GPU=$GPU_IDX PID=$!"
done

echo "===== waiting for all seeds to finish ====="
wait
echo "===== all seeds done ====="

# Aggregate (no script yet — manual print)
echo "  See $OUT/seed*.log for per-seed details"
ls -la $OUT/
