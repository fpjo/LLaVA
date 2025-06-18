# LLaVA标准Prompt格式指南

## 概述

本项目现在使用标准的LLaVA对话格式，确保与LLaVA模型的兼容性和最佳性能。

## 标准LLaVA格式

**训练时使用的格式**: `"USER: <vision>\nDescribe the image in detail.\nASSISTANT: [caption]"`
**推理时使用的格式**: `"USER: <vision>\nDescribe the image in detail.\nASSISTANT:"` (让模型生成描述)

这确保了：
- 与标准LLaVA模型格式完全一致
- 更好的对话理解和响应质量
- 符合多模态对话的行业标准

## 实现细节

### 训练阶段
在数据集中构建训练样本时：
```python
# 在coco_dataset.py中
text = f"USER: {self.vision_token}\nDescribe the image in detail.\nASSISTANT: {caption}"
```

### 推理阶段  
生成描述时：
```python
# 在vlm_model.py中
prompt = f"USER: {self.vision_token}\nDescribe the image in detail.\nASSISTANT:"
```

### 评估阶段
使用与推理相同的格式，确保评估结果的准确性。

## 使用方法

### 推理
```bash
python scripts/inference.py \
  --model_path checkpoints/best_model \
  --image_path test.jpg
```

### 评估
```bash  
python scripts/evaluate.py \
  --model_path checkpoints/best_model
```

所有脚本现在都自动使用标准LLaVA对话格式。

## 技术说明

1. `<vision>` token在训练时被替换为实际的图像特征
2. 推理时，模型接收完整的对话提示，然后生成ASSISTANT的回复
3. 这种格式与主流的LLaVA模型完全兼容，确保最佳性能

## LLaVA格式优势

1. **标准化**: 符合LLaVA社区的标准格式
2. **对话性**: 明确的用户-助手对话结构
3. **指令清晰**: "Describe the image in detail"提供明确的任务指导
4. **兼容性**: 与其他LLaVA模型和工具兼容
