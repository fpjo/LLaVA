import torch
import numpy as np
from PIL import Image
from typing import Dict, List, Any, Optional, Union


def normalize_text(text: str) -> str:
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
