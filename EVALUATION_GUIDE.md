# 模型评估指南

## 简介

本项目提供了精简的评估功能，专注于在COCO测试集上评估训练好的视觉语言模型的性能。我们使用pycocoevalcap包计算两个核心指标：

- **BLEU-4**: 衡量生成文本与参考文本的n-gram重叠度
- **CIDEr**: 专门为图像描述任务设计，基于TF-IDF权重的n-gram相似度

## 快速开始

### 1. 安装依赖

确保已安装所需的包：

```bash
pip install -r requirements.txt
```

### 2. 评估模型

使用以下命令评估训练好的模型：

```bash
python scripts/evaluate.py --model_path checkpoints/best_model
```

### 3. 完整参数

```bash
python scripts/evaluate.py \
    --model_path checkpoints/best_model \
    --data_dir data/coco \
    --output_dir evaluation_results \
    --batch_size 8 \
    --max_length 50 \
    --num_beams 4
```

## 参数说明

- `--model_path`: 训练好的模型路径（必需）
- `--data_dir`: COCO数据集路径
- `--output_dir`: 评估结果保存目录（默认: evaluation_results）
- `--batch_size`: 评估批次大小（默认: 8）
- `--max_length`: 最大生成长度（默认: 50）
- `--num_beams`: beam search束数（默认: 4）

## 输出结果

评估完成后，会在输出目录中生成：

1. `evaluation_results.json`: 详细的评估指标
2. `evaluation_summary.json`: 评估摘要

## 性能指标

### BLEU-4
- 范围: 0-1，越高越好
- 衡量生成文本与参考文本的4-gram重叠度
- 是机器翻译和文本生成的标准评估指标

### CIDEr
- 范围: 0-10，越高越好  
- 专为图像描述任务设计
- 考虑了词频统计和语义相似性

## 示例输出

```
==================================================
EVALUATION RESULTS
==================================================

BLEU-4: 0.2841
CIDEr: 1.0234
==================================================
```

## 注意事项

1. 确保COCO数据集已正确下载和配置
2. 评估需要较长时间，建议使用GPU加速
3. 如果pycocoevalcap安装失败，CIDEr分数会显示为0.0
4. 评估结果会自动保存到指定目录
