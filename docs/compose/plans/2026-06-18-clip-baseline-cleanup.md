# clip-baseline 整理实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use compose:subagent (recommended) 或 compose:execute 按 task 实施。Steps 用 checkbox (`- [ ]`) 跟踪。

**Goal:** 备份整个 clip-baseline 目录，归档过期分支，清理根目录冗余脚本与临时文件，提交未提交改动，新增精简 README.md，保持 output/ 与 analysis/ 现状不变。

**Architecture:** 完全文件级整理，不引入新的代码模块。所有清理操作基于 AGENTS.md §3.1 黑名单（clip/、coop_lora_trainer.py、loralib/layers.py 稳定接口）反向确认。每步 commit 以便回滚。

**Tech Stack:** git 2.x、bash、GNU coreutils（cp、rm、tar）、conda env `lkr2`

**Date:** 2026-06-18

---

## Task 1: 全量备份 clip-baseline → clip-baseline-backup

**Covers:** S1

**Files:**
- Create: `/media/data2/fbh/clip-baseline-backup/`（含 .git/、output/、analysis/ 全部内容）

- [ ] **Step 1: 校验源目录大小与文件数**

```bash
du -sh /media/data2/fbh/clip-baseline
find /media/data2/fbh/clip-baseline -type f | wc -l
```

期望: 输出 clip-baseline 大小（~70M 量级）和文件数（几千到几万）。

- [ ] **Step 2: 检查目标位置无同名冲突**

```bash
ls -d /media/data2/fbh/clip-baseline-backup 2>/dev/null && echo "ERROR: backup already exists" || echo "OK: no conflict"
```

期望: `OK: no conflict`。若冲突则停下询问用户。

- [ ] **Step 3: cp -a 全量复制**

```bash
cp -a /media/data2/fbh/clip-baseline /media/data2/fbh/clip-baseline-backup
```

`-a` 等价 `-dR --preserve=all`，保留权限、时间戳、符号链接、git 目录完整性。**不要用 rsync**——本机同盘 cp -a 最快最稳。

- [ ] **Step 4: 验证备份完整**

```bash
du -sh /media/data2/fbh/clip-baseline-backup
find /media/data2/fbh/clip-baseline-backup -type f | wc -l
diff -q /media/data2/fbh/clip-baseline/.git /media/data2/fbh/clip-baseline-backup/.git
```

期望: 大小、文件数与 Step 1 一致；`diff -q` 无输出（git 目录字节级一致）。

- [ ] **Step 5: 验证备份可独立运行 git 命令**

```bash
git -C /media/data2/fbh/clip-baseline-backup status
git -C /media/data2/fbh/clip-baseline-backup branch -a
```

期望: 第一个 `git status` 显示与源目录完全一致的 uncommitted/untracked 状态；分支列表与源目录完全一致。

- [ ] **Step 6: 写备份验证日志**

```bash
mkdir -p /media/data2/fbh/clip-baseline-backup/.backup_meta
{
  echo "Backup created: $(date -Iseconds)"
  echo "Source size: $(du -sh /media/data2/fbh/clip-baseline | cut -f1)"
  echo "Backup size: $(du -sh /media/data2/fbh/clip-baseline-backup | cut -f1)"
  echo "Source files: $(find /media/data2/fbh/clip-baseline -type f | wc -l)"
  echo "Backup files: $(find /media/data2/fbh/clip-baseline-backup -type f | wc -l)"
  echo "git status:"
  git -C /media/data2/fbh/clip-baseline-backup status --short
} > /media/data2/fbh/clip-baseline-backup/.backup_meta/manifest.txt
cat /media/data2/fbh/clip-baseline-backup/.backup_meta/manifest.txt
```

---

## Task 2: 提交未提交的 WIP 改动

**Covers:** S5

**Files:**
- Modify: `AGENTS.md`（NO-GO 备注，+9 行）
- Modify: `options/options_coop_lora.py`（+14 行）
- Modify: `tir_coop_lora_trainer.py`（+136 行，Fisher calibrated margin 实验代码）
- Commit: 单个 commit，message 标记 WIP

- [ ] **Step 1: 复查 diff 内容**

```bash
git -C /media/data2/fbh/clip-baseline diff --stat
git -C /media/data2/fbh/clip-baseline diff options/options_coop_lora.py tir_coop_lora_trainer.py | head -80
```

确认改动是 Fisher calibrated margin NO-GO 实验残留 + AGENTS.md 备注。

- [ ] **Step 2: 暂存所有 WIP 改动**

```bash
cd /media/data2/fbh/clip-baseline
git add AGENTS.md options/options_coop_lora.py tir_coop_lora_trainer.py
git status --short
```

期望: 3 个文件 staged，无 untracked 残留（untracked 文件在 Task 4 处理）。

- [ ] **Step 3: 单个 WIP commit**

```bash
cd /media/data2/fbh/clip-baseline
git commit -m "WIP: Fisher calibrated margin margin-mode probe (NO-GO 2026-06-16)

Fisher-calibrated per-class-pair margin M_ab = norm(mu_a - mu_b) / sqrt(u^T (S_a + S_b) u)
evaluated as a probe-only score in tir_coop_lora_trainer.py. Diagnostic on
ISIC 100ep x 50 iter: S3=48.48%, S4=48.53% — both below baseline 50.99%.
Verdict: NO-GO. See analysis/fisher_calibrated_diag/ISIC_seed1_ep20_epoch100.md
and analysis/oracle_margin_conclusion.md.

options_coop_lora.py: adds -tir_calibrated flag and helper arg parsers.
tir_coop_lora_trainer.py: gated 'calibrated' branch inside _score_calibrated.
AGENTS.md: appends NO-GO note to current-work section."
```

- [ ] **Step 4: 验证 commit 落地**

```bash
git -C /media/data2/fbh/clip-baseline log --oneline -3
git -C /media/data2/fbh/clip-baseline status
```

期望: HEAD 是新的 WIP commit；`git status` 输出空（clean）。

---

## Task 3: 归档过期本地分支

**Covers:** S2

**Files:**
- 改动: 本地 git refs（创建 archive tag、删除本地分支）。**不动远端分支**。
- 涉及分支（按处理顺序）:
  - 归档删除: `codex/competitive-token-v2`, `v3`, `v4`, `v5`, `v6`, `v7`, `v8`, `v9`, `v10`（9 个）
  - 归档删除: `codex/cls-patch-analysis`, `codex/new-attempts`（2 个）
  - 归档删除: `margin-test`, `margin-test-v2`（2 个）
  - 保留: `main`, `master`, `margin-test-clean`（当前）, `tir-margin-cov-softplus`

- [ ] **Step 1: 确认当前所在分支是 margin-test-clean**

```bash
cd /media/data2/fbh/clip-baseline
git rev-parse --abbrev-ref HEAD
```

期望: `margin-test-clean`。**若不是，先停下**——切到 margin-test-clean 再继续（`git checkout margin-test-clean`）。

- [ ] **Step 2: 验证 codex 9 个分支可合并到同一 tag**

```bash
cd /media/data2/fbh/clip-baseline
git log --oneline codex/competitive-token-v10 | head -3
git merge-base codex/competitive-token-v2 codex/competitive-token-v10
```

期望: v10 是 9 个中最新的且每个分支大致线性演化。如果某个分支与其他不共享祖先，打单独的 tag。

- [ ] **Step 3: 创建 archive tag 指向 v10（保留 9 个分支的演化终点）**

```bash
cd /media/data2/fbh/clip-baseline
git tag archive/codex-competitive-token-snapshot-20260519 codex/competitive-token-v10
git tag -v archive/codex-competitive-token-snapshot-20260519 2>&1 | head -2
```

期望: tag 创建成功，`git show` 能列出 v10 的提交历史。

- [ ] **Step 4: 删除 9 个 codex/competitive-token 分支（本地）**

```bash
cd /media/data2/fbh/clip-baseline
git branch -D codex/competitive-token-v2 codex/competitive-token-v3 codex/competitive-token-v4 \
            codex/competitive-token-v5 codex/competitive-token-v6 codex/competitive-token-v7 \
            codex/competitive-token-v8 codex/competitive-token-v9 codex/competitive-token-v10
git branch | grep competitive-token
```

期望: 第二个命令无输出（已全部删除）。若 git 因未合并 commit 拒绝，看错误信息再判断——若是真未合并的实验数据，应保留分支并向用户报告。

- [ ] **Step 5: 归档并删除 cls-patch-analysis 与 new-attempts**

```bash
cd /media/data2/fbh/clip-baseline
git tag archive/codex-cls-patch-analysis-20260518 codex/cls-patch-analysis
git tag archive/codex-new-attempts-20260519 codex/new-attempts
git branch -D codex/cls-patch-analysis codex/new-attempts
git tag | grep archive/
```

期望: 3 个 archive tag 已创建，2 个分支已删除。

- [ ] **Step 6: 归档并删除 margin-test 与 margin-test-v2**

```bash
cd /media/data2/fbh/clip-baseline
git tag archive/margin-test-20260520 margin-test
git tag archive/margin-test-v2-20260520 margin-test-v2
git branch -D margin-test margin-test-v2
git branch
```

期望: 本地分支仅剩 `main`、`master`、`margin-test-clean`、`tir-margin-cov-softplus`。

- [ ] **Step 7: 验证远端未受影响**

```bash
cd /media/data2/fbh/clip-baseline
git branch -a
```

期望: `remotes/origin/...` 下所有原始分支**仍在**。本地只少了刚才删除的 13 个。

---

## Task 4: 清理根目录冗余脚本与临时文件

**Covers:** S3, S4

**Files to delete**（按 AGENTS.md §3.1 黑名单反向确认无引用后删除）:
- `output.log`, `test.txt`（根目录临时残留）
- `__pycache__/`
- `find_log.py`, `read_log.py`, `rm_ckpt.py`
- `verify_fisher_calibrated.py`, `verify_margin_mahalanobis.py`, `verify_oracle_all_margin.py`, `verify_hypothesis.py`
- `batch_multiprocess_run.py`, `batch_multiprocess_finetune.py`
- `options.py`（根目录旧版）
- `dist_compare_not.py`
- `extract_imagenet_features.py`
- `tir_fisher_coop_lora_trainer.py`（NO-GO 后无实验价值，移至 `analysis/_archive/2026-06-16-fisher-no-go/`）

**Files to keep**: 所有 `tir_*.py`（除 fisher 外）、`coop_*trainer.py`、`network_*.py`、`lora_trainer.py`、`analysis/` 全部、`REPORT_*.md`、`AGENTS.md`、`TIR_DEV_GUIDE.md`、`paper.txt`、`docs/`、`README.md`（待 Task 6 创建）

- [ ] **Step 1: 复查要删除的文件是否被 trainer / 文档引用**

```bash
cd /media/data2/fbh/clip-baseline
echo "=== references in *.py ==="
grep -rln "verify_fisher_calibrated\|verify_margin_mahalanobis\|verify_oracle_all_margin\|verify_hypothesis\|batch_multiprocess_run\|batch_multiprocess_finetune\|find_log\|read_log\|rm_ckpt\|extract_imagenet_features\|dist_compare_not" --include="*.py" --include="*.md" . 2>/dev/null | grep -v -E "^./analysis/|^./output/|verify_|read_log\.py|find_log\.py|rm_ckpt\.py|batch_|extract_|dist_compare_not" | head -30
echo "=== references in options/ ==="
grep -rln "from .*options import\|import .*options" options/ 2>/dev/null
echo "=== references in docs ==="
grep -rln "options\.py" --include="*.md" . 2>/dev/null | grep -v -E "/output/" | head -10
```

期望: 第一段无任何 trainer/options 引用（只有 analysis/ 与 output/、与被查文件本身）。第二段检查根 `options.py` 是否被导入。第三段检查 README/AGENTS.md 是否提到 `options.py`（AGENTS.md §3 写的是 `options/options_coop_lora.py` 子包，根 `options.py` 可删）。

- [ ] **Step 2: 移动 tir_fisher_coop_lora_trainer.py 到 analysis/_archive**

```bash
cd /media/data2/fbh/clip-baseline
mkdir -p analysis/_archive/2026-06-16-fisher-no-go
git mv tir_fisher_coop_lora_trainer.py analysis/_archive/2026-06-16-fisher-no-go/
ls analysis/_archive/2026-06-16-fisher-no-go/
```

期望: 文件已移动（用 `git mv` 保留 git 跟踪状态）。

- [ ] **Step 3: 在 archive 目录写 README 标注结案**

```bash
cat > /media/data2/fbh/clip-baseline/analysis/_archive/2026-06-16-fisher-no-go/README.md <<'EOF'
# Fisher Calibrated Margin — NO-GO 2026-06-16

## Verdict
**NO-GO.** Per-class-pair Fisher directional margin M_ab = ‖μ_a − μ_b‖ / √(uᵀ (Σ_a + Σ_b) u) underperforms baseline on ISIC.

## Diagnostic
- Phase 1 (20 ep oracle cov): D2 Spearman = +0.394 (counter-intuitive: larger margin → harder to classify)
- Phase 2 (100 ep × 50 iter, training): S3 = 48.48%, S4 = 48.53% — both below baseline 50.99%
- See: `analysis/oracle_margin_conclusion.md`, `analysis/fisher_calibrated_diag/ISIC_seed1_ep20_epoch100.md`

## Archived Files
- `tir_fisher_coop_lora_trainer.py` (was: `/tir_fisher_coop_lora_trainer.py`)
- Future re-attempts: keep this archive for reproducibility. New variants should be branched off main or `tir-margin-cov-softplus`.
EOF
```

- [ ] **Step 4: 删除根目录临时文件与一次性脚本**

```bash
cd /media/data2/fbh/clip-baseline
rm -v output.log test.txt \
      find_log.py read_log.py rm_ckpt.py \
      verify_fisher_calibrated.py verify_margin_mahalanobis.py \
      verify_oracle_all_margin.py verify_hypothesis.py \
      batch_multiprocess_run.py batch_multiprocess_finetune.py \
      options.py dist_compare_not.py extract_imagenet_features.py
```

期望: 14 个文件删除成功。

- [ ] **Step 5: 删除 __pycache__**

```bash
cd /media/data2/fbh/clip-baseline
rm -rfv __pycache__ analysis/__pycache__ 2>/dev/null
find . -name __pycache__ -type d -not -path "./clip/*" -not -path "./loralib/*" 2>/dev/null
```

期望: 根级与 analysis/ 下 __pycache__ 已删。`clip/` 与 `loralib/` 下的 __pycache__ 也可清（已被 .gitignore，下次跑会重新生成）。

- [ ] **Step 6: 校验删除后根目录文件清单**

```bash
cd /media/data2/fbh/clip-baseline
ls -la
```

期望: 根目录清爽，包含 AGENTS.md、README.md（待建）、TIR_DEV_GUIDE.md、paper.txt、REPORT_*.md、所有 trainer.py、methods/、data/、options/、clip/、loralib/、analysis/、docs/、output/、.git/、.gitignore、imagenet_class_index.json、find_name.py、find_name_novel.py、lora_utils.py、optimizer.py、utils.py、network_test_coop_lora.py、network_train_coop_lora.py、coop_trainer.py、tir_*.py（除 fisher）。

- [ ] **Step 7: Stage 所有删除与移动**

```bash
cd /media/data2/fbh/clip-baseline
git add -A
git status --short
```

期望: 一系列 `D`（删除）与 `R`（重命名 = `tir_fisher_coop_lora_trainer.py → analysis/_archive/.../tir_fisher_coop_lora_trainer.py`）与新增的 `analysis/_archive/2026-06-16-fisher-no-go/README.md`。

- [ ] **Step 8: 单个 commit 完成清理**

```bash
cd /media/data2/fbh/clip-baseline
git commit -m "chore: clean up repo — archive redundant scripts and stale branches

- Delete root-level one-off scripts (find_log/read_log/rm_ckpt, verify_*, batch_*,
  options.py, dist_compare_not, extract_imagenet_features)
- Delete root-level temp files (output.log, test.txt, __pycache__)
- Move tir_fisher_coop_lora_trainer.py to analysis/_archive/2026-06-16-fisher-no-go/
  with README documenting NO-GO verdict and pointers to diagnostic reports
- Archive 13 local branches (codex/competitive-token-v2..v10, codex/cls-patch-analysis,
  codex/new-attempts, margin-test, margin-test-v2) as git tags under archive/
- output/ and analysis/ contents preserved as-is per user direction"
```

- [ ] **Step 9: 验证工作区干净 + 备份仍完好**

```bash
cd /media/data2/fbh/clip-baseline
git status
git log --oneline -5
ls -d /media/data2/fbh/clip-baseline-backup
git -C /media/data2/fbh/clip-baseline-backup log --oneline -3
```

期望: 当前 repo 干净、2 个新 commit（Task 2 + Task 4）落地。备份目录未受任何操作影响。

---

## Task 5: 在 AGENTS.md 追加"已结案实验"指针

**Covers:** S4, S6

**Files:**
- Modify: `AGENTS.md`（在 §9 末尾追加一节）

- [ ] **Step 1: 查看 AGENTS.md 末尾**

```bash
tail -20 /media/data2/fbh/clip-baseline/AGENTS.md
```

- [ ] **Step 2: 追加 §10 已结案实验章节**

```bash
cat >> /media/data2/fbh/clip-baseline/AGENTS.md <<'EOF'

---

## 11. 已结案实验（archived 2026-06-18）

| 实验 | 结论 | 归档位置 | 报告 |
|------|------|---------|------|
| Fisher calibrated margin | NO-GO | `analysis/_archive/2026-06-16-fisher-no-go/` | `analysis/oracle_margin_conclusion.md`、`analysis/fisher_calibrated_diag/ISIC_seed1_ep20_epoch100.md` |
| codex/competitive-token-v2..v10 | 9 个分支已超 1 个月 | git tag `archive/codex-competitive-token-snapshot-20260519` | — |
| codex/cls-patch-analysis, codex/new-attempts | 1 个月前实验 | git tag `archive/codex-cls-patch-analysis-20260518`、`archive/codex-new-attempts-20260519` | — |
| margin-test, margin-test-v2 | 已被 margin-test-clean 取代 | git tag `archive/margin-test-20260520`、`archive/margin-test-v2-20260520` | — |

**还原指引**：在 `clip-baseline-backup/` 中可找到所有删除前的状态（创建于 2026-06-18）。被移动到 `analysis/_archive/` 的 trainer 仍可单独跑。
EOF
```

- [ ] **Step 3: 提交 AGENTS.md 更新**

```bash
cd /media/data2/fbh/clip-baseline
git add AGENTS.md
git commit -m "docs: add §11 归档指针（已结案实验 + 分支还原指引）"
```

---

## Task 6: 新增精简 README.md

**Covers:** S6

**Files:**
- Create: `README.md`（根目录）

- [ ] **Step 1: 写 README.md**

```bash
cat > /media/data2/fbh/clip-baseline/README.md <<'EOF'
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
EOF
```

- [ ] **Step 2: 提交 README**

```bash
cd /media/data2/fbh/clip-baseline
git add README.md
git commit -m "docs: add minimal README.md (3-line intro + 5-shot baseline command)"
```

---

## Task 7: 最终验证

**Covers:** S7

**Files:** 无（只读验证）

- [ ] **Step 1: git 状态干净 + 备份存在**

```bash
cd /media/data2/fbh/clip-baseline
git status
ls -d /media/data2/fbh/clip-baseline-backup
git -C /media/data2/fbh/clip-baseline-backup log --oneline -5
```

期望: 当前 `git status` 空；备份目录存在且 git log 显示原 HEAD（未被破坏）。

- [ ] **Step 2: 备份与原目录大小对比**

```bash
du -sh /media/data2/fbh/clip-baseline /media/data2/fbh/clip-baseline-backup
```

期望: 备份 = 原目录（cp -a 字节级一致）。如果原目录因本任务 commit 变化，备份应**仍保留 commit 前的状态**。

- [ ] **Step 3: 验证两个 trainer 的 CLI 入口可解析**

```bash
cd /media/data2/fbh/clip-baseline
/media/data1/miniconda3/envs/lkr2/bin/python coop_lora_trainer.py -h 2>&1 | head -10
/media/data1/miniconda3/envs/lkr2/bin/python tir_coop_lora_trainer.py -h 2>&1 | head -10
```

期望: 两个 trainer 都能正常解析 argparse 并打印 usage（不要求实际跑——只是确认 import 链没断）。

- [ ] **Step 4: 验证 archive 目录与 README**

```bash
cd /media/data2/fbh/clip-baseline
ls analysis/_archive/2026-06-16-fisher-no-go/
cat analysis/_archive/2026-06-16-fisher-no-go/README.md | head -5
ls /media/data2/fbh/clip-baseline/README.md
head -5 /media/data2/fbh/clip-baseline/README.md
```

- [ ] **Step 5: 验证本地分支列表**

```bash
cd /media/data2/fbh/clip-baseline
git branch
git tag | grep archive/
```

期望: 本地分支 4 个（main / master / margin-test-clean / tir-margin-cov-softplus）。archive/ 下 6 个 tag（v10 + cls-patch + new-attempts + margin-test + margin-test-v2 — 注意 v2..v9 共用 v10 snapshot，所以是 5 个独立的 archive tag）。

- [ ] **Step 6: 写最终交付摘要**

```bash
{
  echo "=== clip-baseline cleanup summary $(date -Iseconds) ==="
  echo "--- git log (last 8 commits) ---"
  git log --oneline -8
  echo "--- local branches ---"
  git branch
  echo "--- archive tags ---"
  git tag | grep archive/
  echo "--- root directory ---"
  ls -1 /media/data2/fbh/clip-baseline | head -40
  echo "--- backup size ---"
  du -sh /media/data2/fbh/clip-baseline-backup
  echo "--- current size ---"
  du -sh /media/data2/fbh/clip-baseline
} > /tmp/cleanup_summary.txt
cat /tmp/cleanup_summary.txt
```

---

## 备注

- **本次操作不可逆点**：Task 3 Step 4（删除 9 个 codex 分支）。删除前已用 `git tag` 创建 archive tag，分支内容可从 tag 重建（`git branch <name> <tag>`）。如需完全还原，从 `clip-baseline-backup/` 拷贝 `.git/` 覆盖即可。
- **不做的事**（按用户指示）:
  - 不改 `output/`、`analysis/` 下的实验内容
  - 不动 `tir_coop_lora_trainer.py` 的方法逻辑（仅 commit 现有 WIP）
  - 不清理 `docs/compose/plans/` 历史 plans
- **Task 间顺序严格**：1 → 2 → 3 → 4 → 5 → 6 → 7。每步可独立 `git log` 验证。
