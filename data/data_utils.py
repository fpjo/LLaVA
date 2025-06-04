import torch
import numpy as np
from PIL import Image
from typing import Dict, List, Any, Optional, Union


def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    自定义批处理函数
    
    Args:
        batch: 批次数据列表
        
    Returns:
        批处理后的数据字典
    """
    pixel_values = torch.stack([item['pixel_values'] for item in batch])
    input_ids = torch.stack([item['input_ids'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])
    labels = torch.stack([item['labels'] for item in batch])
    
    # 收集元数据
    image_ids = [item['image_id'] for item in batch]
    captions = [item['caption'] for item in batch]
    
    return {
        'pixel_values': pixel_values,
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': labels,
        'image_ids': image_ids,
        'captions': captions
    }


def preprocess_image(image: Union[str, Image.Image], 
                    image_processor: Any) -> torch.Tensor:
    """
    预处理图像
    
    Args:
        image: 图像路径或PIL图像
        image_processor: 图像处理器
        
    Returns:
        处理后的图像张量
    """
    if isinstance(image, str):
        image = Image.open(image).convert('RGB')
    
    return image_processor(image, return_tensors="pt")['pixel_values']


def preprocess_text(text: str, 
                   tokenizer: Any, 
                   max_length: int = 128,
                   vision_token: str = "<vision>") -> Dict[str, torch.Tensor]:
    """
    预处理文本
    
    Args:
        text: 输入文本
        tokenizer: 分词器
        max_length: 最大长度
        vision_token: 视觉token
        
    Returns:
        编码后的文本
    """
    # 添加视觉token
    if not text.startswith(vision_token):
        text = f"{vision_token} {text}"
    
    return tokenizer(
        text,
        max_length=max_length,
        padding='max_length',
        truncation=True,
        return_tensors="pt"
    )


def create_caption_prompt(caption: str, vision_token: str = "<vision>") -> str:
    """
    创建描述提示
    
    Args:
        caption: 原始描述
        vision_token: 视觉token
        
    Returns:
        格式化的提示
    """
    return f"{vision_token} {caption}"


def normalize_text(text: str) -> str:
    """
    标准化文本
    
    Args:
        text: 输入文本
        
    Returns:
        标准化后的文本
    """
    # 移除多余的空格
    text = ' '.join(text.split())
    
    # 转换为小写
    text = text.lower()
    
    # 移除标点符号（可选）
    import string
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    return text.strip()


def compute_text_metrics(predictions: List[str], 
                        references: List[List[str]]) -> Dict[str, float]:
    """
    计算文本评估指标
    
    Args:
        predictions: 预测文本列表
        references: 参考文本列表（每个样本可能有多个参考）
        
    Returns:
        评估指标字典
    """
    from nltk.translate.bleu_score import corpus_bleu
    from nltk.translate.meteor_score import meteor_score
    import nltk
    
    # 确保下载所需的数据
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
    
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('wordnet')
    
    # 准备数据
    pred_tokens = [pred.split() for pred in predictions]
    ref_tokens = [[ref.split() for ref in refs] for refs in references]
    
    # 计算BLEU分数
    bleu_1 = corpus_bleu(ref_tokens, pred_tokens, weights=(1, 0, 0, 0))
    bleu_2 = corpus_bleu(ref_tokens, pred_tokens, weights=(0.5, 0.5, 0, 0))
    bleu_3 = corpus_bleu(ref_tokens, pred_tokens, weights=(0.33, 0.33, 0.33, 0))
    bleu_4 = corpus_bleu(ref_tokens, pred_tokens, weights=(0.25, 0.25, 0.25, 0.25))
    
    # 计算METEOR分数
    meteor_scores = []
    for pred, refs in zip(predictions, references):
        # METEOR需要单个参考，这里取第一个
        if refs:
            score = meteor_score([refs[0]], pred)
            meteor_scores.append(score)
    
    meteor_avg = np.mean(meteor_scores) if meteor_scores else 0.0
    
    return {
        'bleu_1': bleu_1,
        'bleu_2': bleu_2,
        'bleu_3': bleu_3,
        'bleu_4': bleu_4,
        'meteor': meteor_avg
    }


def save_results(results: Dict[str, Any], 
                save_path: str):
    """
    保存结果
    
    Args:
        results: 结果字典
        save_path: 保存路径
    """
    import json
    
    with open(save_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Results saved to {save_path}")


def load_config(config_path: str) -> Dict[str, Any]:
    """
    加载配置文件
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        配置字典
    """
    import yaml
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    return config
