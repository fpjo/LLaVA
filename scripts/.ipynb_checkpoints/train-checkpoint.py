#!/usr/bin/env python3
"""
训练脚本 - 在COCO数据集上训练视觉语言模型
"""

import os
import sys
import argparse
import torch
import json
import warnings
from pathlib import Path

# 过滤transformers相关警告
warnings.filterwarnings("ignore", message=".*loss_type.*")
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from models.vlm_model import create_vlm_model
from models.vision_encoder import get_vision_encoder
from models.language_model import get_language_model
from data.coco_dataset import create_data_loaders
from training.trainer import VLMTrainer
from training.config import DEFAULT_CONFIG, get_config_from_args, validate_config
from transformers import AutoImageProcessor, AutoTokenizer


def setup_model_and_data(config):
    """
    设置模型和数据
    
    Args:
        config: 配置字典
        
    Returns:
        model, train_loader, val_loader, test_loader
    """
    print("Setting up model and data...")
    
    # 创建图像处理器和分词器
    vision_model_name = config["vision_model_name"]
    language_model_name = config["language_model_name"]
    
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
    
    # 添加特殊token
    special_tokens = [config["vision_token"]]
    tokenizer.add_special_tokens({'additional_special_tokens': special_tokens})
    
    # 创建数据加载器
    print("Creating data loaders...")
    train_loader, val_loader, test_loader = create_data_loaders(
        config=config,
        image_processor=image_processor,
        tokenizer=tokenizer
    )
    
    # 创建模型
    print("Creating VLM model...")
    model = create_vlm_model(config)
    
    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Trainable ratio: {trainable_params/total_params:.2%}")
    
    return model, train_loader, val_loader, test_loader


def main():
    parser = argparse.ArgumentParser(description="Train Vision-Language Model")
    
    # 基本参数
    parser.add_argument("--config_file", type=str, help="配置文件路径")
    parser.add_argument("--output_dir", type=str, default="checkpoints", help="输出目录")
    parser.add_argument("--resume_from", type=str, help="从检查点恢复训练")
    parser.add_argument("--sft_mode", action="store_true", help="启用SFT训练模式")
    parser.add_argument("--freeze_language_model", action="store_true", help="冻结语言模型大部分参数")
    parser.add_argument("--trainable_language_layers", type=int, default=2, help="语言模型可训练层数")
    
    # 训练参数
    parser.add_argument("--num_epochs", type=int, help="训练轮数")
    parser.add_argument("--batch_size", type=int, help="批次大小")
    parser.add_argument("--learning_rate", type=float, help="学习率")
    parser.add_argument("--gradient_accumulation_steps", type=int, help="梯度累积步数")
    
    # 模型参数
    parser.add_argument("--vision_model", type=str, help="视觉模型名称")
    parser.add_argument("--language_model", type=str, help="语言模型名称")
    parser.add_argument("--connector_type", type=str, choices=["mlp", "attention"], help="连接器类型")
    
    # 数据参数
    parser.add_argument("--data_dir", type=str, help="数据目录")
    parser.add_argument("--max_length", type=int, help="最大序列长度")
    
    # 其他参数
    parser.add_argument("--use_wandb", action="store_true", help="使用wandb记录")
    parser.add_argument("--wandb_project", type=str, default="vlm-image-captioning", help="wandb项目名")
    parser.add_argument("--run_name", type=str, help="运行名称")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    
    args = parser.parse_args()
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # 获取配置
    config = get_config_from_args(args)
    
    # 从命令行参数更新配置
    if args.vision_model:
        config["vision_model_name"] = args.vision_model
    if args.language_model:
        config["language_model_name"] = args.language_model
    if args.connector_type:
        config["connector_type"] = args.connector_type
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
    if args.sft_mode:
        config["sft_mode"] = True
    if args.freeze_language_model:
        config["freeze_language_model"] = True
    if args.trainable_language_layers:
        config["trainable_language_layers"] = args.trainable_language_layers
    
    # 验证配置
    config = validate_config(config)
    
    # 打印配置
    print("Training Configuration:")
    print(json.dumps(config, indent=2))
    
    # 设置模型和数据
    try:
        model, train_loader, val_loader, test_loader = setup_model_and_data(config)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please download the COCO dataset first:")
        print("python scripts/download_coco.py")
        sys.exit(1)
    
    # 创建训练器
    trainer = VLMTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config
    )
    
    if args.resume_from:
        print(f"Resuming training from {args.resume_from}")
        trainer.load_checkpoint(args.resume_from)
    
    # 开始训练
    try:
        trainer.train()
        print("Training completed successfully!")
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        trainer._save_model("interrupted")
        print("Model saved as 'interrupted'")
    except Exception as e:
        print(f"Training failed with error: {e}")
        # 保存当前状态
        trainer._save_model("failed")
        print("Model saved as 'failed'")
        raise


if __name__ == "__main__":
    main()
