# Image Captioning with Vision-Language Model

这是一个基于预训练视觉编码器和大语言模型的图像描述生成项目，在COCO数据集上训练和评估。

## 项目结构

```
├── models/
│   ├── __init__.py
│   ├── vision_encoder.py      # 视觉编码器 (ResNet/ViT)
│   ├── language_model.py      # 语言模型包装
│   ├── connector.py           # 视觉-语言连接器
│   └── vlm_model.py          # 完整的VLM模型
├── data/
│   ├── __init__.py
│   ├── coco_dataset.py       # COCO数据集处理
│   └── data_utils.py         # 数据处理工具
├── training/
│   ├── __init__.py
│   ├── trainer.py            # 训练器
│   └── config.py             # 配置文件
├── evaluation/
│   ├── __init__.py
│   ├── evaluator.py          # 评估器
│   └── metrics.py            # 评估指标
├── scripts/
│   ├── train.py              # 训练脚本
│   ├── evaluate.py           # 评估脚本
│   ├── inference.py          # 推理脚本
│   ├── download_coco.py      # 下载COCO数据集
│   └── demo.py               # 演示脚本
├── configs/
│   └── default_config.yaml   # 默认配置
└── requirements.txt
```

## 快速开始

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 测试系统
```bash
python scripts/demo.py
```

### 3. 下载COCO数据集
```bash
python scripts/download_coco.py --data_dir data/coco
```

### 4. 训练模型
```bash
# 使用默认配置
python scripts/train.py

# 自定义配置
python scripts/train.py \
  --vision_model microsoft/resnet-50 \
  --language_model microsoft/DialoGPT-small \
  --batch_size 16 \
  --num_epochs 10 \
  --learning_rate 2e-5
```

### 5. 评估模型
```bash
python scripts/evaluate.py --model_path checkpoints/best_model
```

### 6. 推理生成描述
```bash
# 单张图像
python scripts/inference.py \
  --model_path checkpoints/best_model \
  --image_path path/to/image.jpg

# 批量图像
python scripts/inference.py \
  --model_path checkpoints/best_model \
  --image_dir path/to/images/
```

## 模型架构

1. **视觉编码器**: 将输入图像编码为特征向量
   - 支持ResNet系列 (microsoft/resnet-50)
   - 支持ViT系列 (google/vit-base-patch16-224)

2. **连接器**: 将视觉特征映射到语言模型的输入空间
   - MLP连接器 (默认)
   - 注意力连接器

3. **语言模型**: 基于视觉特征生成描述文本
   - 支持GPT系列 (microsoft/DialoGPT-small)
   - 支持LLaMA系列
   - 支持Qwen系列

## 配置说明

### 模型配置
```yaml
model:
  vision_model_name: "microsoft/resnet-50"
  language_model_name: "microsoft/DialoGPT-small"
  connector_type: "mlp"
  use_lora: true
  freeze_vision_backbone: true
  freeze_llm: true
```

### 训练配置
```yaml
training:
  num_epochs: 10
  learning_rate: 2.0e-5
  batch_size: 16
  gradient_accumulation_steps: 4
  warmup_steps: 1000
```

### 评估配置
```yaml
evaluation:
  max_generation_length: 50
  num_beams: 4
  do_sample: false
  temperature: 1.0
```

## 评估指标

项目支持多种标准的图像描述评估指标：

- **BLEU-1/2/3/4**: 基于n-gram匹配的指标
- **CIDEr**: 基于TF-IDF的共识评估指标
- **METEOR**: 基于词对齐的指标
- **ROUGE-L**: 基于最长公共子序列的指标
- **SPICE**: 基于语义命题的指标

## 使用示例

### 训练自定义模型
```bash
python scripts/train.py \
  --vision_model google/vit-base-patch16-224 \
  --language_model Qwen/Qwen2-0.5B \
  --connector_type attention \
  --batch_size 8 \
  --num_epochs 15 \
  --use_wandb \
  --wandb_project my-vlm-project
```

### 评估不同模型
```bash
# 评估ResNet+GPT模型
python scripts/evaluate.py \
  --model_path checkpoints/resnet_gpt_model \
  --output_dir results/resnet_gpt

# 评估ViT+Qwen模型
python scripts/evaluate.py \
  --model_path checkpoints/vit_qwen_model \
  --output_dir results/vit_qwen
```

### 批量推理
```bash
python scripts/inference.py \
  --model_path checkpoints/best_model \
  --image_dir test_images/ \
  --output_file results.json \
  --save_format json \
  --num_beams 5 \
  --max_length 50
```

## 性能优化

### 内存优化
- 使用梯度累积减少显存使用
- 启用混合精度训练 (AMP)
- 使用LoRA微调减少可训练参数

### 训练加速
- 支持多GPU训练
- 数据并行加载
- 梯度检查点 (如需要)

## 故障排除

### 常见问题

1. **CUDA内存不足**
   ```bash
   # 减少批次大小
   python scripts/train.py --batch_size 8 --gradient_accumulation_steps 8
   ```

2. **数据集未找到**
   ```bash
   # 重新下载数据集
   python scripts/download_coco.py --force
   ```

3. **模型加载失败**
   ```bash
   # 检查模型路径和配置文件
   ls -la checkpoints/best_model/
   ```

### 调试模式
```bash
# 使用小数据集快速测试
python scripts/train.py \
  --batch_size 4 \
  --num_epochs 1 \
  --save_steps 100 \
  --eval_steps 50
```

## 贡献

欢迎提交Issue和Pull Request！

## 许可证

MIT License
