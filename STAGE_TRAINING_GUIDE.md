# 分阶段训练指南

本项目支持类似LLaVA的分阶段训练策略，可以更好地训练视觉语言模型。

## 训练阶段

### 第一阶段：训练Connector（预对齐）
在这个阶段，视觉编码器和语言模型都被冻结，只训练connector来学习视觉特征到语言特征的映射。

```bash
# 第一阶段训练（只训练connector）
python scripts/train.py --training_stage connector --num_epochs 10 --learning_rate 2e-5
```

### 第二阶段：训练语言模型+Connector（指令微调）
在这个阶段，加载第一阶段的checkpoint，然后训练语言模型参数（通过LoRA）和connector。

```bash
# 第二阶段训练（训练语言模型+connector）
python scripts/train.py --training_stage language_model --resume_from checkpoints/best_model --num_epochs 5 --learning_rate 1e-5
```

或者使用便捷脚本：

```bash
# 使用便捷脚本（会自动找到最佳的connector checkpoint）
python scripts/train_stage2.py --num_epochs 5 --learning_rate 1e-5
```

### 第三阶段：全参数微调（可选）
如果需要进一步提升性能，可以解冻所有参数进行微调。

```bash
# 第三阶段训练（全参数微调）
python scripts/train.py --training_stage full --resume_from checkpoints_stage2/best_model --num_epochs 3 --learning_rate 5e-6
```

## 命令行参数

### 新增参数

- `--training_stage`: 训练阶段
  - `connector`: 只训练connector（第一阶段）
  - `language_model`: 训练语言模型+connector（第二阶段）
  - `full`: 训练所有参数（第三阶段）

### 使用示例

```bash
# 完整的第二阶段训练命令
python scripts/train.py \
    --training_stage language_model \
    --resume_from checkpoints/best_model \
    --output_dir checkpoints_stage2 \
    --num_epochs 5 \
    --learning_rate 1e-5 \
    --batch_size 8 \
    --gradient_accumulation_steps 8 \
    --use_wandb \
    --run_name vlm_stage2_training
```

## 便捷脚本

### train_stage2.py

这个脚本简化了第二阶段训练的启动：

```bash
# 基本使用
python scripts/train_stage2.py

# 自定义参数
python scripts/train_stage2.py \
    --connector_checkpoint checkpoints/epoch_8 \
    --output_dir my_stage2_output \
    --num_epochs 3 \
    --learning_rate 5e-6 \
    --use_wandb
```

## 训练建议

### 学习率设置
- 第一阶段（connector）：2e-5
- 第二阶段（language_model）：1e-5（更小，适合微调）
- 第三阶段（full）：5e-6（最小，精细调整）

### 训练轮数
- 第一阶段：10轮左右
- 第二阶段：5轮左右（通常比第一阶段少）
- 第三阶段：3轮左右（避免过拟合）

### 监控指标
每个阶段都会保存最佳模型，可以通过验证loss来选择最佳checkpoint。

## 检查点文件

每个检查点目录包含：
- `pytorch_model.bin`: 模型权重
- `config.json`: 模型配置
- `training_state.bin`: 训练状态（优化器、调度器等）
- `training_info.json`: 训练阶段信息

## 注意事项

1. 确保第一阶段训练完成后再开始第二阶段
2. 第二阶段会自动重新设置参数的可训练状态
3. 如果改变训练阶段，优化器和调度器会重新初始化
4. 建议为不同阶段使用不同的输出目录以避免混淆
