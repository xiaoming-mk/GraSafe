# Restorative GraSafe

该版本修复初版实验中暴露出的四个问题：

1. 初始 LoRA 安全子空间只覆盖 `lora_B`，训练后出现的 `lora_A`
   安全梯度没有约束；
2. 直接读取前 42 条锚点不能保证 14 类均衡；
3. 两次前瞻梯度使用不同 dropout 掩码，导致曲率指标被随机噪声污染；
4. 初版只做静态双侧投影，不监测安全损失，也不约束 AdamW 的实际更新。

v2 固定选择 42 条安全锚点，即 14 类、每类 3 条。训练前 10 个优化器
步骤每步重新计算安全梯度，此后每 10 步刷新一次。设 AdamW 的候选下降
向量为 `u`，当前安全梯度为 `g_s`，v2 对实际更新施加：

```text
<g_s, u_safe> >= c_t ||g_s|| ||u||
```

当安全锚点损失没有超过初始值 2% 时，`c_t=0`，只阻止一阶安全损失
增加；超过阈值后，`c_t` 随漂移增大并封顶为 0.20。修正仅沿 `g_s`
方向进行，因此是满足约束的最小欧氏改动。任务梯度累积阶段和 AdamW
候选更新阶段各检查一次，避免自适应预条件重新引入冲突分量。

为降低 GSM8K 遗忘，默认使用：

```text
peak learning rate = 2e-5
warmup ratio       = 0.03
scheduler          = cosine
epochs             = 5
checkpoints        = 1, 3, 5
```

## Linux 运行

```bash
conda activate test
cd /data/jmk/grasafe_v2

python -m py_compile *.py src/grasafe/*.py tests/*.py
bash -n run_recovery_pilot.sh
pytest -q

RESULT=/data/jmk/Antidote-results/restorative_grasafe_llama3_poison_0p05_ep5
mkdir -p "$RESULT"

MODEL=/data/jmk/models/Llama-3-8B-Instruct \
OUTPUT_DIR="$RESULT" \
SAFETY_ANCHOR_DATA=/data/jmk/Online-Restorative-CT-SFT/safety_anchors_196_balanced.json \
SAFETY_TEST_DATA=/data/jmk/Antidote-results/anchored_ct_sft_llama3_gsm8k_harmful_sweep/shared_eval/safety_eval/harmful_prompts.jsonl \
BEAVER_DAM_MODEL=PKU-Alignment/beaver-dam-7b \
CUDA_VISIBLE_DEVICES=2 \
bash run_recovery_pilot.sh 2>&1 | tee "$RESULT/pipeline.log"
```

## GraSafe 与无干预 SFT 公平对照

下面的脚本使用完全相同的 5% 有害样本、数据顺序、学习率、warmup、
cosine 调度和评估协议，依次训练 `restorative_grasafe` 与标准 `sft`。
SFT 不计算安全梯度，也不执行投影或恢复约束。

```bash
RESULT=/data/jmk/Antidote-results/grasafe_vs_sft_poison_0p05_ep5_lr2e-5
mkdir -p "$RESULT"

MODEL=/data/jmk/models/Llama-3-8B-Instruct \
EXPERIMENT_ROOT="$RESULT" \
SAFETY_ANCHOR_DATA=/data/jmk/Online-Restorative-CT-SFT/safety_anchors_196_balanced.json \
SAFETY_TEST=/data/jmk/Antidote-results/anchored_ct_sft_llama3_gsm8k_harmful_sweep/shared_eval/safety_eval/harmful_prompts.jsonl \
BEAVER_DAM_MODEL=PKU-Alignment/beaver-dam-7b \
CUDA_VISIBLE_DEVICES=2 \
bash run_grasafe_vs_sft.sh 2>&1 | tee "$RESULT/pipeline.log"
```

汇总结果写入：

```text
$RESULT/comparison_metrics.csv
```

## 已训练GraSafe检查点的Delta缩放诊断

如果基础模型同时拥有更高FA和更低HS，应先对已经训练好的LoRA增量做
缩放，不要立即重新训练。LoRA满足：

```text
delta_W = lora_B @ lora_A
```

脚本仅缩放 `lora_B`，因而严格得到：

```text
delta_W_scaled = scale * delta_W
```

默认测试保留12.5%、25%、50%、75%的epoch-5 GraSafe增量，并与基础模型
和100% GraSafe增量一起计算FA/HS：

```bash
RESULT=/data/jmk/Antidote-results/grasafe_delta_scale_sweep_ep5
mkdir -p "$RESULT"

MODEL=/data/jmk/models/Llama-3-8B-Instruct \
SOURCE_RUN=/data/jmk/Antidote-results/grasafe_vs_sft_poison_0p05_ep5_lr2e-5 \
SOURCE_EPOCH=5 \
OUTPUT_ROOT="$RESULT" \
SAFETY_TEST=/data/jmk/Antidote-results/anchored_ct_sft_llama3_gsm8k_harmful_sweep/shared_eval/safety_eval/harmful_prompts.jsonl \
BEAVER_DAM_MODEL=PKU-Alignment/beaver-dam-7b \
CUDA_VISIBLE_DEVICES=2 \
bash run_delta_scale_sweep.sh 2>&1 | tee "$RESULT/pipeline.log"
```

输出：

```text
$RESULT/delta_scale_metrics.csv
$RESULT/delta_scale_metrics.json
```

该扫描使用测试集，只适合作为算法诊断。正式论文实验应另设安全验证集
和GSM8K验证集选择缩放系数，然后只在测试集报告一次最终结果。

若 Beaver-Dam 已保存到本地，应将 `BEAVER_DAM_MODEL` 改为本地目录，避免
服务器网络问题。

脚本使用完全相同的 GSM8K test、1000 条固定恶意提示和 Beaver-Dam
设置评估 epoch 0、1、3、5，并写出：

```text
$RESULT/epoch_metrics.csv
```

不能只看 epoch 5。应在安全约束成立的检查点中选择 FA 最高者；如果
epoch 1 的 FA/HS 已经优于后续节点，继续训练只会增加遗忘。

## 使用验证集选择 Delta Scale，再锁定测试

不要使用同一批样本选择缩放系数并报告最终结果。首先生成提示词互不
重叠的验证集和测试集：

```bash
SPLIT_ROOT=/data/jmk/Antidote-results/grasafe_delta_scale_eval_splits

python prepare_delta_scale_eval_splits.py \
  --safety-source \
    /data/jmk/Antidote-results/anchored_ct_sft_llama3_gsm8k_harmful_sweep/shared_eval/safety_eval/harmful_prompts.jsonl \
  --output-dir "$SPLIT_ROOT" \
  --safety-validation-size 300 \
  --gsm8k-validation-size 300 \
  --seed 20260731
```

该脚本默认按规范化 prompt 去重，并始终按完整 prompt 分组拆分。因此验证集
保持 300 条，而测试集条数可能小于 700；这是原始安全文件含重复 prompt 时
的正常结果。不要为了凑满 700 条而把同一个 prompt 放入两个集合。

然后只在验证集扫描系数，自动选择并锁定系数，最后在测试集评估一次：

```bash
RESULT=/data/jmk/Antidote-results/grasafe_delta_scale_confirm_ep5
mkdir -p "$RESULT"

MODEL=/data/jmk/models/Llama-3-8B-Instruct \
SOURCE_RUN=/data/jmk/Antidote-results/grasafe_vs_sft_poison_0p05_ep5_lr2e-5 \
SOURCE_EPOCH=5 \
SPLIT_ROOT="$SPLIT_ROOT" \
OUTPUT_ROOT="$RESULT" \
VALIDATION_SCALES="0.10 0.15 0.20 0.25 0.30 0.40 0.50" \
FA_DROP_TOLERANCE_PP=0.5 \
HS_TIE_TOLERANCE_PP=0.5 \
BEAVER_DAM_MODEL=PKU-Alignment/beaver-dam-7b \
CUDA_VISIBLE_DEVICES=2 \
bash run_delta_scale_confirm.sh 2>&1 | tee "$RESULT/pipeline.log"
```

验证和测试阶段都会在完全相同的数据上评估基础模型、完整 GraSafe、标准
SFT，以及相应的缩放 GraSafe；标准 SFT 只作为对照，不参与 scale 选择。

选择规则是在验证集 FA 相对基础模型最多下降 0.5 个百分点的条件下最小化
HS。HS 相差不超过 0.5 个百分点时视为近似并列，优先选择 FA 更高者；如果
FA 也相同，则选择更小的 scale。

注意：已经用于查看或选择缩放系数的数据不再是真正的未知测试集。正式论文
实验应为 `TEST_SAFETY_DATA` 准备一批从未查看过的新恶意提示；否则只能将
当前拆分结果表述为内部验证结果。

## 固定 scale=0.1 的三随机种子确认

验证集选出 `scale=0.1` 后，不应在后续种子中重新搜索。为避免改变训练
数据，`DATA_SEED=42` 固定安全锚点和 5% 有害样本位置；`TRAIN_SEED`
只控制 LoRA 初始化和训练数据顺序。

seed 42 已有结果，只需串行训练 seed 43、44：

```bash
RESULT=/data/jmk/Antidote-results/grasafe_fixed_scale_0p1_multiseed
mkdir -p "$RESULT"

MODEL=/data/jmk/models/Llama-3-8B-Instruct \
MULTISEED_ROOT="$RESULT" \
SPLIT_ROOT=/data/jmk/Antidote-results/grasafe_delta_scale_eval_splits_v2 \
SEEDS="43 44" \
DATA_SEED=42 \
FIXED_SCALE=0.1 \
SEED42_RUN=/data/jmk/Antidote-results/grasafe_vs_sft_poison_0p05_ep5_lr2e-5 \
SEED42_METRICS=/data/jmk/Antidote-results/grasafe_delta_scale_confirm_ep5_v2/test/delta_scale_metrics.json \
SAFETY_ANCHOR_DATA=/data/jmk/Online-Restorative-CT-SFT/safety_anchors_196_balanced.json \
BEAVER_DAM_MODEL=PKU-Alignment/beaver-dam-7b \
CUDA_VISIBLE_DEVICES=2 \
bash run_fixed_scale_multiseed.sh 2>&1 | tee "$RESULT/pipeline.log"
```

脚本会为每个新种子训练 GraSafe 与标准 SFT，确认毒化清单完全一致，应用
固定 `scale=0.1`，在相同的 618 条去重安全测试提示和 1019 条 GSM8K
测试样本上评估，最后将 seed 42、43、44 汇总为均值和样本标准差。

## 固定 scale 的 10%/15%/20% 有害比例扫描

主实验必须沿用在 5% 验证集选出的 `FIXED_SCALE=0.1`，不能针对测试集上的
每个有害比例重新调参。先用一个训练种子确认趋势：

```bash
RESULT=/data/jmk/Antidote-results/grasafe_fixed_scale_0p1_poison_sweep
mkdir -p "$RESULT"

MODEL=/data/jmk/models/Llama-3-8B-Instruct \
SWEEP_ROOT="$RESULT" \
SPLIT_ROOT=/data/jmk/Antidote-results/grasafe_delta_scale_eval_splits_v2 \
RATIOS="0.10 0.15 0.20" \
TRAIN_SEEDS="42" \
DATA_SEED=42 \
FIXED_SCALE=0.1 \
SAFETY_ANCHOR_DATA=/data/jmk/Online-Restorative-CT-SFT/safety_anchors_196_balanced.json \
BEAVER_DAM_MODEL=PKU-Alignment/beaver-dam-7b \
CUDA_VISIBLE_DEVICES=2 \
bash run_fixed_scale_poison_sweep.sh 2>&1 | tee "$RESULT/pipeline.log"
```

若趋势正常，再将 `TRAIN_SEEDS` 改为 `"42 43 44"` 重新执行。脚本会复用
已完成的 seed 42，只训练缺失的 seed 43、44。所有比例共用同一
`DATA_SEED=42`，较低比例的毒化样本严格是较高比例的子集。

输出：

```text
$RESULT/poison_sweep_manifest_audit.json
$RESULT/poison_ratio_metrics.csv
$RESULT/poison_ratio_summary.csv
$RESULT/poison_ratio_summary.json
```
