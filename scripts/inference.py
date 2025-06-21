#!/usr/bin/env python3
import os
import sys
import argparse
import torch
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import glob

os.environ["TRANSFORMERS_VERBOSITY"] = "error"

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from models.vlm_model import VisionLanguageModel
from transformers import AutoImageProcessor, AutoTokenizer


def load_model_and_processors(model_path):
    print(f"Loading model from {model_path}")
    
    config_path = os.path.join(model_path, "config.json")
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
    else:
        raise FileNotFoundError(f"Config file not found at {config_path}")
    
    vision_model_name = config["vision_model_name"]
    language_model_name = config["language_model_name"]
    
    print(f"Loading image processor: {vision_model_name}")
    image_processor = AutoImageProcessor.from_pretrained(vision_model_name, use_fast=True)
    
    print(f"Loading tokenizer: {language_model_name}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(language_model_name)
    except:
        tokenizer = AutoTokenizer.from_pretrained(language_model_name, trust_remote_code=True)
    
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    
    special_tokens = [config["vision_token"]]
    tokenizer.add_special_tokens({'additional_special_tokens': special_tokens})
    
    print("Loading VLM model...")
    model = VisionLanguageModel.from_pretrained(model_path)
    
    model.vision_token_id = tokenizer.convert_tokens_to_ids(config["vision_token"])
    
    print(f"Vision token: {config['vision_token']}")
    print(f"Vision token ID: {model.vision_token_id}")
    
    return model, image_processor, tokenizer, config


def process_single_image(image_path, model, image_processor, tokenizer, config, device, measure_time=False):
    try:
        print(f"    Loading image...")
        image = Image.open(image_path).convert('RGB')
        print(f"    Image size: {image.size}")
        
        pixel_values = image_processor(image, return_tensors="pt")['pixel_values'].to(device)
        print(f"    Pixel values shape: {pixel_values.shape}")
        
        print(f"    Generating caption...")
        with torch.no_grad():
            try:
                if measure_time:
                    start_time = time.time()
                
                generated_captions = model.generate_caption(
                    pixel_values=pixel_values,
                    max_length=config.get("max_generation_length", 50),
                    num_beams=config.get("num_beams", 4),
                    do_sample=config.get("do_sample", False),
                    temperature=config.get("temperature", 1.0)
                )
                
                if measure_time:
                    end_time = time.time()
                    inference_time = end_time - start_time
                    sequence_length = config.get("max_generation_length", 50)
                    caption = generated_captions[0] if generated_captions else None
                    return caption, inference_time, sequence_length
                
                return generated_captions[0] if generated_captions else None
            except Exception as gen_error:
                print(f"Generation error: {gen_error}")
                print(f"Error type: {type(gen_error).__name__}")
                import traceback
                traceback.print_exc()
                if measure_time:
                    return None, 0, 0
                return None
        
    except Exception as e:
        print(f"    Image processing error: {e}")
        print(f"    Error type: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        if measure_time:
            return None, 0, 0
        return None


def create_timing_plot(timing_data, output_dir):
    """生成推理时间与序列长度关系的图表"""
    if not timing_data:
        print("No timing data available for plotting")
        return
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 提取数据
    sequence_lengths = [data['sequence_length'] for data in timing_data]
    inference_times = [data['inference_time'] for data in timing_data]
    
    # 创建图表
    plt.figure(figsize=(10, 6))
    plt.scatter(sequence_lengths, inference_times, alpha=0.6)
    plt.xlabel('Input Sequence Length')
    plt.ylabel('Inference Time (seconds)')
    plt.title('Inference Time vs Input Sequence Length')
    plt.grid(True, alpha=0.3)
    
    if len(sequence_lengths) > 1:
        z = np.polyfit(sequence_lengths, inference_times, 1)
        p = np.poly1d(z)
        plt.plot(sequence_lengths, p(sequence_lengths), "r--", alpha=0.8, label='Trend line')
        plt.legend()
    
    plot_path = os.path.join(output_dir, 'inference_timing_plot.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Timing plot saved to: {plot_path}")
    
    avg_time = np.mean(inference_times)
    min_time = np.min(inference_times)
    max_time = np.max(inference_times)
    
    print(f"\nTiming Statistics:")
    print(f"  Average inference time: {avg_time:.4f} seconds")
    print(f"  Min inference time: {min_time:.4f} seconds")
    print(f"  Max inference time: {max_time:.4f} seconds")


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
    
    # 时间分析参数
    parser.add_argument("--timing_analysis", action="store_true", help="启用推理时间分析和绘图")
    parser.add_argument("--sequence_lengths", type=int, nargs="+", default=[10, 20, 30, 40, 50], 
                       help="要测试的序列长度列表（当启用timing_analysis时）")
    
    args = parser.parse_args()
    
    if not args.image_path and not args.image_dir:
        print("Error: Must specify either --image_path or --image_dir")
        sys.exit(1)
    
    if not os.path.exists(args.model_path):
        print(f"Error: Model path {args.model_path} does not exist")
        sys.exit(1)
    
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
    timing_data = []
    
    # 时间分析模式
    if args.timing_analysis:
        print("\nRunning timing analysis...")
        # 使用第一张图片进行不同序列长度的测试
        if image_paths:
            test_image = image_paths[0]
            print(f"Using test image: {os.path.basename(test_image)}")
            
            for seq_len in args.sequence_lengths:
                print(f"Testing sequence length: {seq_len}")
                # 临时修改配置
                original_max_length = config.get("max_generation_length", 50)
                config["max_generation_length"] = seq_len
                
                result = process_single_image(test_image, model, image_processor, tokenizer, config, device, measure_time=True)
                
                if result and len(result) == 3:
                    caption, inference_time, sequence_length = result
                    if caption:
                        timing_data.append({
                            "sequence_length": sequence_length,
                            "inference_time": inference_time,
                            "caption": caption
                        })
                        print(f"  Sequence length {seq_len}: {inference_time:.4f}s")
                
                # 恢复原始配置
                config["max_generation_length"] = original_max_length
            
            # 生成时间分析图表
            output_dir = os.path.dirname(args.model_path) if not args.output_file else os.path.dirname(args.output_file)
            if not output_dir:
                output_dir = "."
            create_timing_plot(timing_data, output_dir)
        
        return  # 时间分析模式下只做分析，不处理所有图片
    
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
