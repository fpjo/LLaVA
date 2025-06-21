# Image Captioning with Vision-Language Model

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

### 3. 训练模型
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
python scripts/inference.py \
  --model_path checkpoints/best_model \
  --image_path path/to/image.jpg
```