#!/usr/bin/env python3
"""
演示脚本 - 快速测试VLM模型的功能
"""

import os
import sys
import torch
import json
from pathlib import Path
from PIL import Image
import numpy as np

# 设置transformers日志级别为error，抑制警告信息
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from models.vlm_model import create_vlm_model
from transformers import AutoImageProcessor, AutoTokenizer
from training.config import DEFAULT_CONFIG


def create_dummy_image(size=(224, 224)):
    """创建一个虚拟图像用于测试"""
    # 创建一个随机彩色图像
    image_array = np.random.randint(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(image_array)


def test_model_creation():
    """测试模型创建"""
    print("Testing model creation...")
    
    config = DEFAULT_CONFIG.copy()
    
    try:
        model = create_vlm_model(config)
        print("✓ Model created successfully")
        
        # 统计参数
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        print(f"  Trainable ratio: {trainable_params/total_params:.2%}")
        
        return model
        
    except Exception as e:
        print(f"✗ Model creation failed: {e}")
        return None


def test_data_processing(model):
    """测试数据处理"""
    print("\nTesting data processing...")
    
    try:
        # 加载处理器
        vision_model_name = DEFAULT_CONFIG["vision_model_name"]
        language_model_name = DEFAULT_CONFIG["language_model_name"]
        
        image_processor = AutoImageProcessor.from_pretrained(vision_model_name, use_fast=True)
        tokenizer = AutoTokenizer.from_pretrained(language_model_name)
        
        # 设置pad_token
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token or '[PAD]'
        
        # 添加特殊token
        special_tokens = [DEFAULT_CONFIG["vision_token"]]
        tokenizer.add_special_tokens({'additional_special_tokens': special_tokens})
        
        print("✓ Processors loaded successfully")
        
        # 测试图像处理
        dummy_image = create_dummy_image()
        pixel_values = image_processor(dummy_image, return_tensors="pt")['pixel_values']
        print(f"✓ Image processing: {pixel_values.shape}")
        
        # 测试文本处理
        test_caption = "A beautiful sunset over the mountains"
        text = f"{DEFAULT_CONFIG['vision_token']} {test_caption}"
        
        encoding = tokenizer(
            text,
            max_length=DEFAULT_CONFIG["max_length"],
            padding='max_length',
            truncation=True,
            return_tensors="pt"
        )
        
        print(f"✓ Text processing: input_ids {encoding['input_ids'].shape}")
        
        return image_processor, tokenizer, pixel_values, encoding
        
    except Exception as e:
        print(f"✗ Data processing failed: {e}")
        return None, None, None, None


def test_forward_pass(model, pixel_values, encoding):
    """测试前向传播"""
    print("\nTesting forward pass...")
    
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        
        # 移动数据到设备
        pixel_values = pixel_values.to(device)
        input_ids = encoding['input_ids'].to(device)
        attention_mask = encoding['attention_mask'].to(device)
        labels = input_ids.clone()  # 简单的标签
        
        # 前向传播
        model.eval()
        with torch.no_grad():
            outputs = model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
        
        print(f"✓ Forward pass successful")
        print(f"  Logits shape: {outputs['logits'].shape}")
        if outputs['loss'] is not None:
            print(f"  Loss: {outputs['loss'].item():.4f}")
        
        return True
        
    except Exception as e:
        print(f"✗ Forward pass failed: {e}")
        return False


def test_generation(model, pixel_values):
    """测试生成功能"""
    print("\nTesting caption generation...")
    
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        pixel_values = pixel_values.to(device)
        
        # 生成描述
        model.eval()
        generated_captions = model.generate_caption(
            pixel_values=pixel_values,
            max_length=20,
            num_beams=2,
            do_sample=False
        )
        
        print(f"Generated caption: '{generated_captions[0]}'")
        
        return True
        
    except Exception as e:
        print(f"Caption generation failed: {e}")
        return False


def test_save_load(model):
    """测试模型保存和加载"""
    print("\nTesting model save/load...")
    
    try:
        # 临时保存目录
        save_dir = "temp_model_test"
        os.makedirs(save_dir, exist_ok=True)
        
        # 保存模型
        model.save_pretrained(save_dir)
        print("✓ Model saved successfully")
        
        # 加载模型
        from models.vlm_model import VisionLanguageModel
        loaded_model = VisionLanguageModel.from_pretrained(save_dir)
        print("✓ Model loaded successfully")
        
        # 清理
        import shutil
        shutil.rmtree(save_dir)
        
        return True
        
    except Exception as e:
        print(f"✗ Model save/load failed: {e}")
        return False


def main():
    print("VLM Demo - Testing Model Functionality")
    print("=" * 50)
    
    # 设置设备信息
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"CUDA version: {torch.version.cuda}")
    
    print("=" * 50)
    
    # 测试序列
    tests_passed = 0
    total_tests = 5
    
    # 1. 测试模型创建
    model = test_model_creation()
    if model is not None:
        tests_passed += 1
    else:
        print("Stopping tests due to model creation failure")
        return
    
    # 2. 测试数据处理
    image_processor, tokenizer, pixel_values, encoding = test_data_processing(model)
    if image_processor is not None:
        tests_passed += 1
    else:
        print("Stopping tests due to data processing failure")
        return
    
    # 3. 测试前向传播
    if test_forward_pass(model, pixel_values, encoding):
        tests_passed += 1
    
    # 4. 测试生成功能
    if test_generation(model, pixel_values):
        tests_passed += 1
    
    # 5. 测试保存/加载
    if test_save_load(model):
        tests_passed += 1
    
    # 总结
    print("\n" + "=" * 50)
    print(f"Tests completed: {tests_passed}/{total_tests} passed")
    
    if tests_passed == total_tests:
        print("✓ All tests passed! The VLM system is working correctly.")
        print("\nNext steps:")
        print("1. Download COCO dataset: python scripts/download_coco.py")
        print("2. Start training: python scripts/train.py")
    else:
        print("✗ Some tests failed. Please check the error messages above.")
    
    print("=" * 50)


if __name__ == "__main__":
    main()
