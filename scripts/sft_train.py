#!/usr/bin/env python3
"""
SFT训练脚本 - 从预训练模型继续训练
"""

import os
import sys
import argparse
import torch
import json
import warnings
from pathlib import Path

# 过滤警告
warnings.filterwarnings("ignore", message=".*loss_type.*")
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from models.vlm_model import VisionLanguageModel
from data.coco_dataset import create_data_loaders
from training.trainer import VLMTrainer
from training.config import DEFAULT_CONFIG, get_config_from_args, validate_config
from transformers import AutoImageProcessor, AutoTokenizer


def setup_sft_model_and_data(config, pretrained_path):
    """
    设置SFT模型和数据
    
    Args:
        config: 配置字典
        pretrained_path: 预训练模型路径
        
    Returns:
        model, train_loader, val_loader, test_loader
    """
    print("Setting up SFT model and data...")
    
    # 从预训练模型加载
    print(f"Loading pretrained model from: {pretrained_path}")
    
    # 加载预训练模型的配置，但使用新的训练配置覆盖部分参数
    config_override = {
        "sft_mode": config.get("sft_mode", True),
        "freeze_language_model": config.get("freeze_language_model", False),
        "trainable_language_layers": config.get("trainable_language_layers", 2)
    }
    
    model = VisionLanguageModel.from_pretrained(pretrained_path, config_override)
    
    # 获取原始配置用于数据加载
    original_config = model.config
    
    # 使用原始配置创建数据处理器
    vision_model_name = original_config["vision_model_name"]
    language_model_name = original_config["language_model_name"]
    
    print(f"Loading image processor: {vision_model_name}")
    image_processor = AutoImageProcessor.from_pretrained(vision_model_name, use_fast=True)
    
    print(f"Loading tokenizer: {language_model_name}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(language_model_name)
    except:
        tokenizer = AutoTokenizer.from_pretrained(language_model_name, trust_remote_code=True)
    
    # 设置pad_token
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    
    # 创建数据加载器（使用新的训练配置）
    print("Creating data loaders...")
    train_loader, val_loader, test_loader = create_data_loaders(
        config=config,  # 使用新的配置
        image_processor=image_processor,
        tokenizer=tokenizer
    )
    
    return model, train_loader, val_loader, test_loader


def main():
    parser = argparse.ArgumentParser(description="SFT Train Vision-Language Model")
    
    # 必需参数
    parser.add_argument("--pretrained_model", type=str, required=True, help="预训练模型路径")
    
    # 基本参数
    parser.add_argument("--config_file", type=str, help="配置文件路径")
    parser.add_argument("--output_dir", type=str, default="sft_checkpoints", help="输出目录")
    parser.add_argument("--resume_from", type=str, help="从SFT检查点恢复训练")
    
    # SFT特定参数
    parser.add_argument("--freeze_language_model", action="store_true", help="冻结语言模型大部分参数")
    parser.add_argument("--trainable_language_layers", type=int, default=2, help="语言模型可训练层数")
    
    # 训练参数
    parser.add_argument("--num_epochs", type=int, default=3, help="SFT训练轮数")
    parser.add_argument("--batch_size", type=int, help="批次大小")
    parser.add_argument("--learning_rate", type=float, default=1e-5, help="学习率")
    parser.add_argument("--gradient_accumulation_steps", type=int, help="梯度累积步数")
    
    # 数据参数
    parser.add_argument("--data_dir", type=str, help="数据目录")
    parser.add_argument("--max_length", type=int, help="最大序列长度")
    
    # 其他参数
    parser.add_argument("--use_wandb", action="store_true", help="使用wandb记录")
    parser.add_argument("--wandb_project", type=str, default="vlm-sft", help="wandb项目名")
    parser.add_argument("--run_name", type=str, help="运行名称")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    
    args = parser.parse_args()
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # 获取配置
    config = get_config_from_args(args)
    
    # 设置SFT模式
    config["sft_mode"] = True
    
    # 从命令行参数更新配置
    if args.freeze_language_model:
        config["freeze_language_model"] = True
    if args.trainable_language_layers:
        config["trainable_language_layers"] = args.trainable_language_layers
    if args.data_dir:
        config["data_dir"] = args.data_dir
    if args.max_length:
        config["max_length"] = args.max_length
    if args.use_wandb:
        config["use_wandb"] = True
    if args.wandb_project:
        config["wandb_project"] = args.wandb_project
    if args.run_name:
        config["run_name"] = args.run_name
    
    # 验证配置
    config = validate_config(config)
    
    # 打印配置
    print("SFT Training Configuration:")
    print(json.dumps(config, indent=2))
    
    # 设置模型和数据
    try:
        model, train_loader, val_loader, test_loader = setup_sft_model_and_data(config, args.pretrained_model)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please check the pretrained model path and data directory")
        sys.exit(1)
    
    # 创建训练器
    trainer = VLMTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config
    )
    
    # 如果指定了恢复路径，加载SFT检查点
    if args.resume_from:
        print(f"Resuming SFT training from {args.resume_from}")
        trainer.load_checkpoint(args.resume_from)
    
    # 开始SFT训练
    try:
        print("Starting SFT training...")
        trainer.train()
        print("SFT training completed successfully!")
    except KeyboardInterrupt:
        print("\nSFT training interrupted by user")
        trainer._save_model("sft_interrupted")
        print("Model saved as 'sft_interrupted'")
    except Exception as e:
        print(f"SFT training failed with error: {e}")
        trainer._save_model("sft_failed")
        print("Model saved as 'sft_failed'")
        raise


if __name__ == "__main__":
    main()
