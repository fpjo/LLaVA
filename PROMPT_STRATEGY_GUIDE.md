# Prompt策略使用指南

## 概述

本文档解释了VLM模型中prompt策略的统一使用方法，确保训练、评估和推理阶段的一致性。

## 问题背景

之前存在的不一致性：
- **训练时**: 使用格式 `"<vision> [完整caption]"`
- **推理时**: 使用格式 `"<vision> A"` (guided策略)
- **评估时**: 使用推理时的格式

这种不一致可能导致模型性能下降。

## 解决方案

### 1. 可用的Prompt策略

```python
prompt_strategies = {
    "simple": "<vision>",                    # 仅vision token
    "guided": "<vision> A",                  # 添加引导词
    "descriptive": "<vision> This image shows",  # 描述性开头
    "caption": "<vision> Caption:",          # 标题格式
    "training_style": "<vision>",            # 与训练格式一致（推荐）
}
```

### 2. 推荐策略

**推荐使用 `training_style`**，因为它与训练时的格式最一致：
- 训练时: `"<vision> [caption]"`
- 推理时: `"<vision>"` + 模型生成

## 使用方法

### 在推理脚本中

```bash
# 使用推荐的训练时一致策略
python scripts/inference.py \
  --model_path checkpoints/best_model \
  --image_path test.jpg \
  --prompt_strategy training_style

# 尝试其他策略进行比较
python scripts/inference.py \
  --model_path checkpoints/best_model \
  --image_path test.jpg \
  --prompt_strategy guided
```

### 在评估脚本中

```bash
# 使用训练时一致的策略进行评估
python scripts/evaluate.py \
  --model_path checkpoints/best_model \
  --prompt_strategy training_style
```

### 在代码中程序化设置

```python
from models.vlm_model import VisionLanguageModel

# 加载模型
model = VisionLanguageModel.from_pretrained("checkpoints/best_model")

# 设置prompt策略
model.set_prompt_strategy("training_style")

# 生成描述
captions = model.generate_caption(pixel_values)
```

### 在配置文件中

在 `configs/default_config.yaml` 中：

```yaml
evaluation:
  prompt_strategy: "training_style"  # 确保与训练时一致
```

## 测试工具

使用提供的测试脚本来比较不同策略的效果：

```bash
python scripts/test_prompt_consistency.py --model_path checkpoints/best_model
```

这将显示所有策略的输出对比。

## 性能建议

1. **默认使用 `training_style`**: 与训练时最一致，通常性能最好
2. **实验其他策略**: 可以尝试其他策略看是否对特定类型的图像有更好效果
3. **保持一致性**: 在同一个评估或部署环境中，保持使用相同的策略

## 策略选择指南

- **`training_style`**: 最推荐，与训练数据格式一致
- **`simple`**: 等同于training_style，完全没有额外prompt
- **`guided`**: 可能对生成英文描述有帮助，但与训练格式不完全一致
- **`descriptive`**: 适合需要详细描述的场景
- **`caption`**: 适合标题式短描述

## 注意事项

1. 模型已经在特定格式上训练过，改变prompt策略可能需要重新训练才能达到最佳效果
2. 目前的修改是向后兼容的，默认使用最一致的策略
3. 如果要进行严格的性能评估，建议使用 `training_style` 策略
