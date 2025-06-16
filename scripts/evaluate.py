import os
import sys
import argparse
import torch
import json
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from models.vlm_model import VisionLanguageModel
from data.coco_dataset import create_data_loaders
from evaluation.evaluator import create_evaluator
from training.config import DEFAULT_CONFIG, validate_config
from transformers import AutoImageProcessor, AutoTokenizer


def load_model_and_config(model_path):
    print(f"Loading model from {model_path}")
    
    # 加载配置
    config_path = os.path.join(model_path, "config.json")
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
    else:
        print("Warning: config.json not found, using default config")
        config = DEFAULT_CONFIG.copy()
    
    model = VisionLanguageModel.from_pretrained(model_path)
    
    return model, config


def setup_data(config):
    print("Setting up data loaders...")
    
    vision_model_name = config["vision_model_name"]
    language_model_name = config["language_model_name"]
    
    print(f"Loading image processor: {vision_model_name}")
    image_processor = AutoImageProcessor.from_pretrained(vision_model_name, use_fast=False)
    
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
    train_loader, val_loader, test_loader = create_data_loaders(
        config=config,
        image_processor=image_processor,
        tokenizer=tokenizer
    )
    
    return test_loader


def main():
    parser = argparse.ArgumentParser(description="Evaluate Vision-Language Model")
    
    # 必需参数
    parser.add_argument("--model_path", type=str, required=True, help="模型路径")
    
    # 可选参数
    parser.add_argument("--data_dir", type=str, help="数据目录")
    parser.add_argument("--output_dir", type=str, default="evaluation_results", help="评估结果输出目录")
    parser.add_argument("--batch_size", type=int, help="批次大小")
    parser.add_argument("--max_length", type=int, help="最大生成长度")
    parser.add_argument("--num_beams", type=int, help="beam search数量")
    parser.add_argument("--do_sample", action="store_true", help="使用采样生成")
    parser.add_argument("--temperature", type=float, help="采样温度")
    parser.add_argument("--save_predictions", action="store_true", default=True, help="保存预测结果")
    parser.add_argument("--compute_loss", action="store_true", help="计算测试损失")
    parser.add_argument("--prompt_strategy", type=str, default="training_style",
                       choices=["simple", "guided", "descriptive", "caption", "training_style"],
                       help="Prompt策略选择")
    
    args = parser.parse_args()
    
    # 检查模型路径
    if not os.path.exists(args.model_path):
        print(f"Error: Model path {args.model_path} does not exist")
        sys.exit(1)
    
    # 加载模型和配置
    try:
        model, config = load_model_and_config(args.model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    
    # 从命令行参数更新配置
    if args.data_dir:
        config["data_dir"] = args.data_dir
    if args.output_dir:
        config["output_dir"] = args.output_dir
    if args.batch_size:
        config["eval_batch_size"] = args.batch_size
    if args.max_length:
        config["max_generation_length"] = args.max_length
    if args.num_beams:
        config["num_beams"] = args.num_beams
    if args.do_sample:
        config["do_sample"] = True
    if args.temperature:
        config["temperature"] = args.temperature
    if args.save_predictions:
        config["save_predictions"] = True
    if args.prompt_strategy:
        config["prompt_strategy"] = args.prompt_strategy
    
    # 验证配置
    config = validate_config(config)
    
    # 打印配置
    print("Evaluation Configuration:")
    eval_config = {
        "model_path": args.model_path,
        "data_dir": config.get("data_dir"),
        "output_dir": config.get("output_dir"),
        "max_generation_length": config.get("max_generation_length", 50),
        "num_beams": config.get("num_beams", 4),
        "do_sample": config.get("do_sample", False),
        "temperature": config.get("temperature", 1.0)
    }
    print(json.dumps(eval_config, indent=2))
    
    # 设置数据
    try:
        test_loader = setup_data(config)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please download the COCO dataset first:")
        print("python scripts/download_coco.py")
        sys.exit(1)
    
    print(f"Test dataset size: {len(test_loader.dataset)}")
    
    # 创建评估器
    evaluator = create_evaluator(
        model=model,
        test_loader=test_loader,
        config=config
    )
    
    # 开始评估
    try:
        print("Starting evaluation...")
        
        # 计算测试损失（如果需要）
        if args.compute_loss:
            test_loss = evaluator.compute_loss()
            print(f"Test Loss: {test_loss:.4f}")
        
        # 计算评估指标
        metrics = evaluator.evaluate()
        
        # 保存评估结果摘要
        summary_path = os.path.join(config["output_dir"], "evaluation_summary.json")
        summary = {
            "model_path": args.model_path,
            "test_samples": len(test_loader.dataset),
            "config": eval_config,
            "metrics": metrics
        }
        
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\nEvaluation summary saved to {summary_path}")
        print("Evaluation completed successfully!")
        
        # 返回主要指标
        main_metrics = {
            "BLEU-4": metrics.get("BLEU-4", 0.0),
            "CIDEr": metrics.get("CIDEr", 0.0),
            "METEOR": metrics.get("METEOR", 0.0),
            "ROUGE-L": metrics.get("ROUGE-L", 0.0)
        }
        
        print("\nMain Metrics Summary:")
        for metric, value in main_metrics.items():
            print(f"{metric}: {value:.4f}")
        
    except KeyboardInterrupt:
        print("\nEvaluation interrupted by user")
    except Exception as e:
        print(f"Evaluation failed with error: {e}")
        raise


if __name__ == "__main__":
    main()
