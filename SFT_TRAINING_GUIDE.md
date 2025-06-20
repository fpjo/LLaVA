# SFT训练使用指南

## 概述
此项目现在支持从预训练模型继续进行SFT（Supervised Fine-Tuning）训练。SFT训练模式可以冻结vision encoder，只训练connector和语言模型。

## 使用方法

### 1. 从预训练模型开始SFT训练

```bash
# 基本的SFT训练命令
python scripts/sft_train.py \
    --pretrained_model checkpoints/best_model \
    --output_dir sft_checkpoints \
    --num_epochs 3 \
    --learning_rate 1e-5 \
    --batch_size 8

# 冻结语言模型大部分参数，只训练最后2层
python scripts/sft_train.py \
    --pretrained_model checkpoints/best_model \
    --output_dir sft_checkpoints \
    --freeze_language_model \
    --trainable_language_layers 2 \
    --num_epochs 3 \
    --learning_rate 5e-6 \
    --batch_size 8

# 使用wandb记录训练过程
python scripts/sft_train.py \
    --pretrained_model checkpoints/best_model \
    --output_dir sft_checkpoints \
    --use_wandb \
    --wandb_project "vlm-sft-experiment" \
    --run_name "sft_run_1" \
    --num_epochs 3
```

### 2. 从SFT检查点恢复训练

```bash
python scripts/sft_train.py \
    --pretrained_model checkpoints/best_model \
    --resume_from sft_checkpoints/epoch_2 \
    --output_dir sft_checkpoints \
    --num_epochs 5
```

### 3. 使用原始训练脚本的SFT模式

```bash
# 启用SFT模式
python scripts/train.py \
    --sft_mode \
    --resume_from checkpoints/best_model \
    --output_dir sft_checkpoints \
    --num_epochs 3 \
    --learning_rate 1e-5

# 分阶段训练（推荐）
# 第一阶段：只训练connector
python scripts/train.py \
    --training_stage connector \
    --num_epochs 5 \
    --learning_rate 2e-5

# 第二阶段：训练connector + 语言模型
python scripts/train.py \
    --training_stage language_model \
    --resume_from checkpoints/epoch_5 \
    --num_epochs 10 \
    --learning_rate 1e-5

# 第三阶段：全部一起训练（可选）
python scripts/train.py \
    --training_stage full \
    --resume_from checkpoints/epoch_10 \
    --num_epochs 15 \
    --learning_rate 5e-6
```

## 关键特性

### 1. 自动参数冻结
- **Vision Encoder**: 在SFT模式下自动冻结
- **Connector**: 始终保持可训练
- **Language Model**: 可选择完全训练或只训练最后几层

### 2. 灵活的配置
- `--sft_mode`: 启用SFT训练模式
- `--freeze_language_model`: 冻结语言模型大部分参数
- `--trainable_language_layers`: 指定可训练的语言模型层数（默认2层）

### 3. 继承训练状态
- 从预训练模型加载时，epoch会接着之前的继续
- 优化器和调度器状态可以恢复

### 4. 参数统计
训练开始时会打印详细的参数统计：
```
Total parameters: 1,234,567
Trainable parameters: 234,567
Trainable ratio: 19.00%
Vision Encoder: 0/789,012 trainable
Connector: 123,456/123,456 trainable  
Language Model: 111,111/322,099 trainable
```

## 建议的训练流程

1. **预训练阶段**: 使用 `--training_stage connector` 只训练connector
2. **SFT阶段**: 使用 `sft_train.py` 或 `--sft_mode` 继续训练
3. **精调阶段**: 根据需要调整学习率和可训练参数

## 配置文件支持

可以创建YAML配置文件来管理复杂的训练配置：

```yaml
# sft_config.yaml
model:
  sft_mode: true
  freeze_language_model: true
  trainable_language_layers: 2

training:
  num_epochs: 3
  learning_rate: 1e-5
  batch_size: 8
  gradient_accumulation_steps: 4

data:
  data_dir: "data/coco"
  max_length: 128

logging:
  use_wandb: true
  wandb_project: "vlm-sft"
```

然后使用：
```bash
python scripts/sft_train.py \
    --pretrained_model checkpoints/best_model \
    --config_file sft_config.yaml
```

## 注意事项

1. **学习率**: SFT训练通常使用较小的学习率（1e-5 到 5e-6）
2. **Epoch**: 从预训练模型的epoch继续计数
3. **保存**: 每个epoch都会保存检查点，包含完整的训练状态
4. **内存**: SFT模式减少了可训练参数，有助于节省GPU内存
