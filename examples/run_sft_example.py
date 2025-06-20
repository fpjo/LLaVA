#!/usr/bin/env python3
"""
SFT训练示例 - 简化版本
"""

import os
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

def run_sft_training():
    """运行SFT训练的示例"""
    
    # 检查预训练模型是否存在
    pretrained_model_path = "checkpoints/best_model"
    if not os.path.exists(pretrained_model_path):
        print(f"预训练模型不存在: {pretrained_model_path}")
        print("请先运行预训练或指定正确的模型路径")
        return
    
    # 构建SFT训练命令
    cmd = [
        "python", "scripts/sft_train.py",
        "--pretrained_model", pretrained_model_path,
        "--output_dir", "sft_checkpoints",
        "--num_epochs", "3",
        "--learning_rate", "1e-5",
        "--batch_size", "8",
        "--gradient_accumulation_steps", "4",
        "--freeze_language_model",  # 冻结语言模型大部分参数
        "--trainable_language_layers", "2",  # 只训练最后2层
        "--data_dir", "data/coco",
        "--max_length", "128"
    ]
    
    print("开始SFT训练...")
    print("命令:", " ".join(cmd))
    
    # 执行命令
    import subprocess
    try:
        result = subprocess.run(cmd, check=True, cwd=project_root)
        print("SFT训练完成!")
    except subprocess.CalledProcessError as e:
        print(f"SFT训练失败: {e}")
    except KeyboardInterrupt:
        print("训练被用户中断")

def run_staged_training():
    """运行分阶段训练示例"""
    
    print("开始分阶段训练...")
    
    # 第一阶段：只训练connector (假设已经完成)
    stage1_model = "checkpoints/epoch_5"
    
    # 第二阶段：训练connector + 语言模型
    if os.path.exists(stage1_model):
        cmd = [
            "python", "scripts/train.py",
            "--training_stage", "language_model",
            "--resume_from", stage1_model,
            "--output_dir", "checkpoints_stage2",
            "--num_epochs", "10",
            "--learning_rate", "1e-5"
        ]
        
        print("第二阶段训练 (connector + 语言模型):")
        print(" ".join(cmd))
        
        import subprocess
        try:
            subprocess.run(cmd, check=True, cwd=project_root)
            print("第二阶段训练完成!")
        except Exception as e:
            print(f"第二阶段训练失败: {e}")
    else:
        print(f"第一阶段模型不存在: {stage1_model}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="SFT训练示例")
    parser.add_argument("--mode", choices=["sft", "staged"], default="sft",
                       help="训练模式: sft (直接SFT) 或 staged (分阶段)")
    
    args = parser.parse_args()
    
    if args.mode == "sft":
        run_sft_training()
    elif args.mode == "staged":
        run_staged_training()
