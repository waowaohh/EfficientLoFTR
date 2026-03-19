# LoRA-EfficientLoFTR（Dark3R风格）中文说明

本说明对应当前仓库中的 LoRA 教师-学生微调实现，目标是把 Dark3R 的低光适应思路迁移到 EfficientLoFTR。

## 1. 方案概览

本实现采用三分支训练：

1. 干净图像 -> 冻结教师（Teacher）
- 使用预训练 EfficientLoFTR 权重
- 不参与训练，输出作为“标准目标”

2. 低光噪声图像 -> LoRA学生（Student）
- 在干净图像上在线退化（低光+噪声）
- 学生学习低光域下保持匹配能力

3. 干净图像 -> LoRA学生（Student）
- 约束学生在干净图像上不退化（保持原始能力）

总损失由以下部分组成：
- 低光蒸馏损失（teacher clean vs student lowlight）
- 干净保持损失（teacher clean vs student clean）
- 可选 LoFTR 监督损失（lowlight / clean）

---

## 2. 代码位置

核心文件：

- `src/loftr/lora_utils.py`
  - `LoRALinear`
  - `LoRAConv2d`
  - `inject_lora_into_loftr(...)`
  - `mark_only_lora_trainable(...)`

- `src/lightning/lightning_loftr_dark3r_lora.py`
  - `PL_LoFTR_Dark3RLoRA`
  - 教师冻结、学生 LoRA、三分支训练逻辑

- `train_dark3r_lora.py`
  - 训练入口
  - 默认超参（已给稳健默认值）

---

## 3. LoRA 注入范围

`--lora_targets` 支持以下范围（逗号分隔）：

- `coarse`：coarse transformer（q/k/v/merge/MLP）
- `fine`：fine_preprocess 中 Conv/Linear
- `backbone_stage2`：backbone layer2 中可注入卷积
- `backbone_stage3`：backbone layer3 中可注入卷积
- `backbone_all`：整个 backbone 中可注入卷积

默认建议：
- `coarse,fine,backbone_stage3`

这是在容量、显存、稳定性之间比较平衡的一档。

---

## 4. 稳健默认超参（已写入脚本）

`train_dark3r_lora.py` 当前默认值：

- LoRA
  - `lora_rank = 4`
  - `lora_alpha = 8`
  - `lora_dropout = 0.05`
  - `lora_targets = coarse,fine,backbone_stage3`

- 损失
  - `loss_lowlight_distill = 1.0`
  - `loss_clean_keep = 0.7`
  - `loss_task_lowlight = 0.15`
  - `loss_task_clean = 0.05`

- 在线退化
  - `lowlight_gamma_min/max = 1.6 / 2.6`
  - `lowlight_scale_min/max = 0.35 / 0.65`
  - `noise_std_min/max = 0.005 / 0.03`

- 学习率
  - `true_lr = 5e-4`

---

## 5. 训练命令

在 `EfficientLoFTR` 目录执行：

```bash
python train_dark3r_lora.py <data_cfg_path> <main_cfg_path> \
  --ckpt_path weights/eloftr_outdoor.ckpt \
  --exp_name dark3r_lora_v1
```

如果你想增强低光适应能力（风险：干净域轻微下降），可试：

```bash
python train_dark3r_lora.py <data_cfg_path> <main_cfg_path> \
  --ckpt_path weights/eloftr_outdoor.ckpt \
  --lora_targets coarse,fine,backbone_stage2,backbone_stage3 \
  --loss_lowlight_distill 1.2 \
  --loss_clean_keep 0.6
```

如果你想更保守保持干净性能，可试：

```bash
python train_dark3r_lora.py <data_cfg_path> <main_cfg_path> \
  --ckpt_path weights/eloftr_outdoor.ckpt \
  --loss_lowlight_distill 0.9 \
  --loss_clean_keep 0.9 \
  --loss_task_clean 0.1
```

---

## 6. 日志与检查点

- TensorBoard 日志目录：
  - `logs/tb_logs/<exp_name>/`

- 检查点目录：
  - `logs/tb_logs/<exp_name>/checkpoints/`

训练启动时会输出：
- LoRA 注入范围
- 各模块替换数量统计
- 学生可训练参数量 / 总参数量

---

## 7. 常见问题

### Q1: 提交时报 `bad object HEAD`
通常是子仓库 `.git` pack/index 异常。可通过 `git fetch --all --prune` 恢复对象后再试。

### Q2: 提交时报 `Author identity unknown`
需要设置仓库级身份：

```bash
git config user.name "你的名字"
git config user.email "你的邮箱"
```

### Q3: 低光效果提升但干净图下降
优先调：
- 提高 `loss_clean_keep`
- 适度降低 `loss_lowlight_distill`
- 降低退化强度（gamma/max noise）
- 减小注入范围（例如去掉 `backbone_stage2`）

### Q4: 训练不稳定或 loss 波动大
建议：
- 先把 `true_lr` 降到 `3e-4` 或 `2e-4`
- `lora_rank` 从 4 开始，不要一开始就 16
- 保持 `lora_dropout` 在 `0.05~0.1`

---

## 8. 推荐实验顺序

1. 基线（默认参数）
2. 扩展注入范围（增加 `backbone_stage2`）
3. 调损失权重（提升 clean keep）
4. 调退化强度（与目标场景亮度匹配）

---

## 9. 版本说明

本 README 对应当前仓库内的自定义实现：
- `train_dark3r_lora.py`
- `src/lightning/lightning_loftr_dark3r_lora.py`
- `src/loftr/lora_utils.py`

如果你后续改了注入范围或损失定义，建议同步更新本文件。

