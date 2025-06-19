#!/usr/bin/env python3
import os
import sys
import argparse
import torch
import json
from pathlib import Path
from PIL import Image
import glob

os.environ["TRANSFORMERS_VERBOSITY"] = "error"

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from models.vlm_model import VisionLanguageModel
from transformers import AutoImageProcessor, AutoTokenizer


def load_model_and_processors(model_path):
    print(f"Loading model from {model_path}")
    
    # 加载配置
    config_path = os.path.join(model_path, "config.json")
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
    else:
        raise FileNotFoundError(f"Config file not found at {config_path}")
    
    # 首先设置处理器，与训练时保持一致
    vision_model_name = config["vision_model_name"]
    language_model_name = config["language_model_name"]
    
    print(f"Loading image processor: {vision_model_name}")
    image_processor = AutoImageProcessor.from_pretrained(vision_model_name, use_fast=True)
    
    print(f"Loading tokenizer: {language_model_name}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(language_model_name)
    except:
        tokenizer = AutoTokenizer.from_pretrained(language_model_name, trust_remote_code=True)
    
    # 设置pad_token（与训练时保持一致）
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    
    # 添加特殊token（与训练时保持一致）
    special_tokens = [config["vision_token"]]
    tokenizer.add_special_tokens({'additional_special_tokens': special_tokens})
    
    # 加载模型（使用from_pretrained方法）
    print("Loading VLM model...")
    model = VisionLanguageModel.from_pretrained(model_path)
    
    # 确保模型的分词器与我们设置的一致
    # 重新设置vision_token_id（因为模型可能没有正确保存这个）
    model.vision_token_id = tokenizer.convert_tokens_to_ids(config["vision_token"])
    
    print(f"Vision token: {config['vision_token']}")
    print(f"Vision token ID: {model.vision_token_id}")
    
    return model, image_processor, tokenizer, config


def process_single_image(image_path, model, image_processor, tokenizer, config, device):
    try:
        print(f"    Loading image...")
        # 加载和预处理图像
        image = Image.open(image_path).convert('RGB')
        print(f"    Image size: {image.size}")
        
        pixel_values = image_processor(image, return_tensors="pt")['pixel_values'].to(device)
        print(f"    Pixel values shape: {pixel_values.shape}")
        
        # 生成描述
        print(f"    Generating caption...")
        with torch.no_grad():
            try:
                generated_captions = model.generate_caption(
                    pixel_values=pixel_values,
                    max_length=config.get("max_generation_length", 128),
                    num_beams=config.get("num_beams", 4),
                    do_sample=config.get("do_sample", False),
                    temperature=config.get("temperature", 1.0)
                )
                return generated_captions[0] if generated_captions else None
            except Exception as gen_error:
                print(f"Generation error: {gen_error}")
                print(f"Error type: {type(gen_error).__name__}")
                import traceback
                traceback.print_exc()
                return None
        
    except Exception as e:
        print(f"    Image processing error: {e}")
        print(f"    Error type: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        return None


def main():
    parser = argparse.ArgumentParser(description="Generate captions for images using trained VLM")
    
    # 必需参数
    parser.add_argument("--model_path", type=str, required=True, help="模型路径")
    
    # 输入参数（二选一）
    parser.add_argument("--image_path", type=str, help="单张图像路径")
    parser.add_argument("--image_dir", type=str, help="图像目录路径")
    parser.add_argument("--image_pattern", type=str, default="*.jpg", help="图像文件模式")
    
    # 生成参数
    parser.add_argument("--max_length", type=int, help="最大生成长度")
    parser.add_argument("--num_beams", type=int, default=4, help="beam search数量")
    parser.add_argument("--do_sample", action="store_true", help="使用采样生成")
    parser.add_argument("--temperature", type=float, default=1.0, help="采样温度")
    
    # 输出参数
    parser.add_argument("--output_file", type=str, help="输出文件路径")
    parser.add_argument("--save_format", type=str, choices=["txt", "json"], default="txt", help="输出格式")
    
    args = parser.parse_args()
    
    # 检查输入参数
    if not args.image_path and not args.image_dir:
        print("Error: Must specify either --image_path or --image_dir")
        sys.exit(1)
    
    if not os.path.exists(args.model_path):
        print(f"Error: Model path {args.model_path} does not exist")
        sys.exit(1)
    
    # 加载模型
    try:
        model, image_processor, tokenizer, config = load_model_and_processors(args.model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    if hasattr(model, 'set_prompt_strategy'):
        model.set_prompt_strategy("training_style")
    
    if args.max_length:
        config["max_generation_length"] = args.max_length
    if args.num_beams:
        config["num_beams"] = args.num_beams
    if args.do_sample:
        config["do_sample"] = args.do_sample
    if args.temperature:
        config["temperature"] = args.temperature
    
    print(f"Using device: {device}")
    print(f"Generation config: max_length={config.get('max_generation_length', 50)}, num_beams={config.get('num_beams', 4)}, do_sample={config.get('do_sample', False)}, temperature={config.get('temperature', 1.0)}")
    
    # 收集图像路径
    image_paths = []
    if args.image_path:
        if os.path.exists(args.image_path):
            image_paths = [args.image_path]
        else:
            print(f"Error: Image file {args.image_path} does not exist")
            sys.exit(1)
    
    elif args.image_dir:
        if os.path.exists(args.image_dir):
            pattern = os.path.join(args.image_dir, args.image_pattern)
            image_paths = glob.glob(pattern)
            if not image_paths:
                print(f"No images found with pattern {pattern}")
                sys.exit(1)
        else:
            print(f"Error: Image directory {args.image_dir} does not exist")
            sys.exit(1)
    
    print(f"Found {len(image_paths)} images to process")
    
    results = []
    
    for i, image_path in enumerate(image_paths):
        print(f"Processing image {i+1}/{len(image_paths)}: {os.path.basename(image_path)}")
        
        caption = process_single_image(image_path, model, image_processor, tokenizer, config, device)
        
        if caption:
            result = {
                "image_path": image_path,
                "image_name": os.path.basename(image_path),
                "caption": caption
            }
            results.append(result)
            print(f"  Generated: {caption}")
        else:
            print(f"  Failed to generate caption")
    
    # 保存结果
    if args.output_file:
        output_path = args.output_file
    else:
        output_dir = os.path.dirname(args.model_path)
        if args.image_path:
            base_name = os.path.splitext(os.path.basename(args.image_path))[0]
            output_path = os.path.join(output_dir, f"{base_name}_caption.{args.save_format}")
        else:
            output_path = os.path.join(output_dir, f"captions.{args.save_format}")
    
    if args.save_format == "json":
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
    else:
        with open(output_path, 'w', encoding='utf-8') as f:
            for result in results:
                f.write(f"Image: {result['image_name']}\n")
                f.write(f"Caption: {result['caption']}\n")
                f.write("-" * 50 + "\n")
    
    print(f"\nResults saved to {output_path}")
    
    # 显示统计信息
    if results:
        captions = [r['caption'] for r in results]
        avg_length = sum(len(c.split()) for c in captions) / len(captions)
        print(f"\nStatistics:")
        print(f"  Processed images: {len(results)}")
        print(f"  Average caption length: {avg_length:.1f} words")
        print(f"  Shortest caption: {min(len(c.split()) for c in captions)} words")
        print(f"  Longest caption: {max(len(c.split()) for c in captions)} words")


if __name__ == "__main__":
    main()
