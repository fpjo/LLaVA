#!/usr/bin/env python3
"""
调试脚本 - 检查模型各组件的输出维度
"""

import os
import sys
import torch
from pathlib import Path
from PIL import Image
import numpy as np

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from models.vlm_model import create_vlm_model
from models.vision_encoder import get_vision_encoder
from models.language_model import get_language_model
from models.connector import get_connector
from transformers import AutoImageProcessor, AutoTokenizer
from training.config import DEFAULT_CONFIG


def create_dummy_image(size=(224, 224)):
    """创建一个虚拟图像用于测试"""
    image_array = np.random.randint(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(image_array)


def debug_model_components():
    """调试模型各组件的维度"""
    print("=== Debugging Model Components ===")
    
    config = DEFAULT_CONFIG.copy()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # 1. 测试视觉编码器
    print("\n1. Testing Vision Encoder...")
    vision_encoder = get_vision_encoder(config)
    vision_encoder.to(device)
    
    # 创建虚拟图像
    dummy_image = create_dummy_image()
    image_processor = AutoImageProcessor.from_pretrained(config["vision_model_name"])
    pixel_values = image_processor(dummy_image, return_tensors="pt")['pixel_values'].to(device)
    
    print(f"Input pixel_values shape: {pixel_values.shape}")
    
    with torch.no_grad():
        vision_features = vision_encoder(pixel_values)
    
    print(f"Vision features shape: {vision_features.shape}")
    print(f"Vision hidden size: {vision_encoder.get_hidden_size()}")
    
    # 2. 测试语言模型
    print("\n2. Testing Language Model...")
    language_model = get_language_model(config)
    language_model.to(device)
    
    print(f"Language hidden size: {language_model.get_hidden_size()}")
    
    # 3. 测试连接器
    print("\n3. Testing Connector...")
    vision_hidden_size = vision_encoder.get_hidden_size()
    language_hidden_size = language_model.get_hidden_size()
    
    print(f"Vision -> Language: {vision_hidden_size} -> {language_hidden_size}")
    
    connector = get_connector(
        config=config,
        vision_hidden_size=vision_hidden_size,
        language_hidden_size=language_hidden_size
    )
    connector.to(device)
    
    with torch.no_grad():
        language_features = connector(vision_features)
    
    print(f"Connector output shape: {language_features.shape}")
    
    # 4. 测试完整模型创建（但不运行前向传播）
    print("\n4. Testing Full Model Creation...")
    try:
        model = create_vlm_model(config)
        model.to(device)
        
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Trainable ratio: {trainable_params/total_params*100:.2f}%")
        
        print("✓ Full model created successfully")
        
    except Exception as e:
        print(f"✗ Full model creation failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    debug_model_components()
