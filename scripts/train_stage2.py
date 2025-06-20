#!/usr/bin/env python3
"""
第二阶段训练脚本 - 在已训练的connector基础上训练语言模型
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path

def find_best_connector_checkpoint(checkpoints_dir="checkpoints"):
    checkpoints_path = Path(checkpoints_dir)
    
    if not checkpoints_path.exists():
        print(f"Checkpoints directory {checkpoints_dir} not found!")
        return None
    
    # 查找best_model目录
    best_model_path = checkpoints_path / "best_model"
    if best_model_path.exists():
        return str(best_model_path)
    
    # 如果没有best_model，查找最新的epoch
    epoch_dirs = []
    for item in checkpoints_path.iterdir():
        if item.is_dir() and item.name.startswith("epoch_"):
            try:
                epoch_num = int(item.name.split("_")[1])
                epoch_dirs.append((epoch_num, item))
            except:
                continue
    
    if epoch_dirs:
        # 返回最新的epoch
        epoch_dirs.sort(key=lambda x: x[0], reverse=True)
        return str(epoch_dirs[0][1])
    
    print("No suitable checkpoint found!")
    return None

def main():
    parser = argparse.ArgumentParser(description="Stage 2 Training: Language Model + Connector")
    
    # 基本参数
    parser.add_argument("--connector_checkpoint", type=str, 
                       help="Connector训练的检查点路径（如果不指定，会自动查找best_model）")
    parser.add_argument("--output_dir", type=str, default="checkpoints_stage2", 
                       help="第二阶段训练输出目录")
    parser.add_argument("--num_epochs", type=int, default=5, 
                       help="第二阶段训练轮数（通常比第一阶段少）")
    parser.add_argument("--learning_rate", type=float, default=1e-5, 
                       help="学习率（比第一阶段更小）")
    parser.add_argument("--batch_size", type=int, help="批次大小")
    parser.add_argument("--gradient_accumulation_steps", type=int, help="梯度累积步数")
    
    # 其他参数
    parser.add_argument("--use_wandb", action="store_true", help="使用wandb记录")
    parser.add_argument("--run_name", type=str, default="vlm_stage2_language_model", 
                       help="运行名称")
    
    args = parser.parse_args()
    
    # 查找connector检查点
    if args.connector_checkpoint:
        connector_checkpoint = args.connector_checkpoint
    else:
        print("Looking for best connector checkpoint...")
        connector_checkpoint = find_best_connector_checkpoint()
        
    if not connector_checkpoint:
        print("Error: No connector checkpoint found!")
        print("Please specify --connector_checkpoint or make sure you have trained the connector first.")
        sys.exit(1)
    
    print(f"Using connector checkpoint: {connector_checkpoint}")
    
    # 构建训练命令
    train_cmd = [
        "python", "scripts/train.py",
        "--training_stage", "language_model",
        "--resume_from", connector_checkpoint,
        "--output_dir", args.output_dir,
        "--num_epochs", str(args.num_epochs),
        "--learning_rate", str(args.learning_rate),
        "--run_name", args.run_name
    ]
    
    # 添加可选参数
    if args.batch_size:
        train_cmd.extend(["--batch_size", str(args.batch_size)])
    if args.gradient_accumulation_steps:
        train_cmd.extend(["--gradient_accumulation_steps", str(args.gradient_accumulation_steps)])
    if args.use_wandb:
        train_cmd.append("--use_wandb")
    
    print(f"Running command: {' '.join(train_cmd)}")
    print("\n" + "="*50)
    print("Starting Stage 2 Training: Language Model + Connector")
    print("="*50 + "\n")
    
    # 运行训练
    try:
        result = subprocess.run(train_cmd, check=True)
        print("\n" + "="*50)
        print("Stage 2 Training completed successfully!")
        print("="*50)
    except subprocess.CalledProcessError as e:
        print(f"\nTraining failed with error code: {e.returncode}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        sys.exit(1)

if __name__ == "__main__":
    main()
