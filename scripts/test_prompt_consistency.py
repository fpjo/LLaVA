#!/usr/bin/env python3
"""
测试prompt策略一致性的脚本
"""

import os
import sys
import torch
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from models.vlm_model import VisionLanguageModel
from transformers import AutoImageProcessor
from PIL import Image
import json


def test_prompt_strategies(model_path):
    """
    测试不同prompt策略的输出
    
    Args:
        model_path: 模型路径
    """
    print(f"Loading model from {model_path}")
    
    # 加载配置
    config_path = os.path.join(model_path, "config.json")
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # 加载模型
    model = VisionLanguageModel.from_pretrained(model_path)
    model.eval()
    
    # 加载图像处理器
    vision_model_name = config["vision_model_name"]
    image_processor = AutoImageProcessor.from_pretrained(vision_model_name, use_fast=False)
    
    # 创建一个测试图像（白色背景）
    test_image = Image.new('RGB', (224, 224), color='white')
    pixel_values = image_processor(test_image, return_tensors="pt")['pixel_values']
    
    # 测试不同的prompt策略
    strategies = ["simple", "guided", "descriptive", "caption", "training_style"]
    
    print("\n" + "="*60)
    print("Testing different prompt strategies:")
    print("="*60)
    
    results = {}
    
    for strategy in strategies:
        print(f"\nTesting strategy: {strategy}")
        
        # 设置prompt策略
        model.set_prompt_strategy(strategy)
        
        # 生成描述
        with torch.no_grad():
            captions = model.generate_caption(
                pixel_values=pixel_values,
                max_length=30,
                num_beams=2,
                do_sample=False
            )
        
        results[strategy] = captions[0]
        print(f"Generated: '{captions[0]}'")
    
    print("\n" + "="*60)
    print("Strategy Comparison Summary:")
    print("="*60)
    
    for strategy, caption in results.items():
        print(f"{strategy:15}: '{caption}'")
    
    # 检查训练时格式的prompt
    print("\n" + "="*60)
    print("Training Format Analysis:")
    print("="*60)
    
    vision_token = config.get("vision_token", "<vision>")
    print(f"Vision token: {vision_token}")
    print(f"Training format: '{vision_token} [caption]'")
    print(f"Training_style uses: '{vision_token}'")
    print(f"This should be most consistent with training data.")
    
    return results


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Test prompt strategy consistency")
    parser.add_argument("--model_path", type=str, required=True, help="模型路径")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.model_path):
        print(f"Error: Model path {args.model_path} does not exist")
        sys.exit(1)
    
    try:
        results = test_prompt_strategies(args.model_path)
        print(f"\nTest completed successfully!")
        
    except Exception as e:
        print(f"Error during testing: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
