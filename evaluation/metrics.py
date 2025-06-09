import numpy as np
from typing import Dict, List, Any
import json
import os
from collections import defaultdict


def compute_bleu_scores(predictions: List[str], 
                       references: List[List[str]]) -> Dict[str, float]:
    """
    计算BLEU分数
    
    Args:
        predictions: 预测文本列表
        references: 参考文本列表（每个样本可能有多个参考）
        
    Returns:
        BLEU分数字典
    """
    from nltk.translate.bleu_score import corpus_bleu, sentence_bleu
    import nltk
    
    # 确保下载所需的数据
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
    
    # 准备数据
    pred_tokens = [pred.lower().split() for pred in predictions]
    ref_tokens = [[ref.lower().split() for ref in refs] for refs in references]
    
    # 计算语料库级BLEU分数
    bleu_1 = corpus_bleu(ref_tokens, pred_tokens, weights=(1, 0, 0, 0))
    bleu_2 = corpus_bleu(ref_tokens, pred_tokens, weights=(0.5, 0.5, 0, 0))
    bleu_3 = corpus_bleu(ref_tokens, pred_tokens, weights=(0.33, 0.33, 0.33, 0))
    bleu_4 = corpus_bleu(ref_tokens, pred_tokens, weights=(0.25, 0.25, 0.25, 0.25))
    
    # 计算句子级BLEU分数的平均值
    sentence_bleu_scores = []
    for pred, refs in zip(pred_tokens, ref_tokens):
        score = sentence_bleu(refs, pred)
        sentence_bleu_scores.append(score)
    
    return {
        "BLEU-1": bleu_1,
        "BLEU-2": bleu_2,
        "BLEU-3": bleu_3,
        "BLEU-4": bleu_4,
        "BLEU-avg": np.mean(sentence_bleu_scores)
    }


def compute_cider_score(predictions: List[str], 
                       references: List[List[str]]) -> float:
    """
    计算CIDEr分数
    
    Args:
        predictions: 预测文本列表
        references: 参考文本列表
        
    Returns:
        CIDEr分数
    """
    try:
        from pycocoevalcap.cider.cider import Cider
        
        # 准备数据格式
        gts = {}
        res = {}
        
        for i, (pred, refs) in enumerate(zip(predictions, references)):
            res[i] = [pred]
            gts[i] = refs
        
        # 计算CIDEr分数
        cider = Cider()
        try:
            score, _ = cider.compute_score(gts, res)
            return score
        except (ValueError, Exception) as e:
            print(f"Warning: CIDEr computation failed: {e}")
            print("Skipping CIDEr score calculation")
            return 0.0
    except ImportError:
        print("Warning: pycocoevalcap not installed, CIDEr score not available")
        return 0.0


def compute_meteor_score(predictions: List[str], 
                        references: List[List[str]]) -> float:
    """
    计算METEOR分数
    
    Args:
        predictions: 预测文本列表
        references: 参考文本列表
        
    Returns:
        METEOR分数
    """
    try:
        from pycocoevalcap.meteor.meteor import Meteor
        
        # 准备数据格式
        gts = {}
        res = {}
        
        for i, (pred, refs) in enumerate(zip(predictions, references)):
            res[i] = [pred]
            gts[i] = refs
        
        # 计算METEOR分数
        meteor = Meteor()
        try:
            score, _ = meteor.compute_score(gts, res)
            return score
        except (ValueError, Exception) as e:
            print(f"Warning: METEOR computation failed: {e}")
            print("Skipping METEOR score calculation")
            return 0.0
    except ImportError:
        print("Warning: pycocoevalcap not installed, METEOR score not available")
        return 0.0


def compute_rouge_l_score(predictions: List[str], 
                         references: List[List[str]]) -> float:
    """
    计算ROUGE-L分数
    
    Args:
        predictions: 预测文本列表
        references: 参考文本列表
        
    Returns:
        ROUGE-L分数
    """
    try:
        from pycocoevalcap.rouge.rouge import Rouge
        
        # 准备数据格式
        gts = {}
        res = {}
        
        for i, (pred, refs) in enumerate(zip(predictions, references)):
            res[i] = [pred]
            gts[i] = refs
        
        # 计算ROUGE-L分数
        rouge = Rouge()
        try:
            score, _ = rouge.compute_score(gts, res)
            return score
        except (ValueError, Exception) as e:
            print(f"Warning: ROUGE-L computation failed: {e}")
            print("Skipping ROUGE-L score calculation")
            return 0.0
    except ImportError:
        print("Warning: pycocoevalcap not installed, ROUGE-L score not available")
        return 0.0


def compute_spice_score(predictions: List[str], 
                       references: List[List[str]]) -> float:
    """
    计算SPICE分数
    
    Args:
        predictions: 预测文本列表
        references: 参考文本列表
        
    Returns:
        SPICE分数
    """
    try:
        from pycocoevalcap.spice.spice import Spice
        
        # 准备数据格式
        gts = {}
        res = {}
        
        for i, (pred, refs) in enumerate(zip(predictions, references)):
            res[i] = [pred]
            gts[i] = refs
        
        # 计算SPICE分数
        spice = Spice()
        try:
            score, _ = spice.compute_score(gts, res)
            return score
        except (ValueError, Exception) as e:
            print(f"Warning: SPICE computation failed: {e}")
            print("Skipping SPICE score calculation")
            return 0.0
        
        return score
    except ImportError:
        print("Warning: pycocoevalcap not installed, SPICE score not available")
        return 0.0


def compute_all_metrics(predictions: List[str], 
                       references: List[List[str]]) -> Dict[str, float]:
    """
    计算所有评估指标
    
    Args:
        predictions: 预测文本列表
        references: 参考文本列表
        
    Returns:
        所有评估指标的字典
    """
    print("Computing BLEU scores...")
    bleu_scores = compute_bleu_scores(predictions, references)
    
    print("Computing CIDEr score...")
    cider_score = compute_cider_score(predictions, references)
    
    print("Computing METEOR score...")
    meteor_score = compute_meteor_score(predictions, references)
    
    print("Computing ROUGE-L score...")
    rouge_l_score = compute_rouge_l_score(predictions, references)
    
    print("Computing SPICE score...")
    spice_score = compute_spice_score(predictions, references)
    
    # 合并所有指标
    all_metrics = {
        **bleu_scores,
        "CIDEr": cider_score,
        "METEOR": meteor_score,
        "ROUGE-L": rouge_l_score,
        "SPICE": spice_score
    }
    
    return all_metrics


def compute_diversity_metrics(predictions: List[str]) -> Dict[str, float]:
    """
    计算生成文本的多样性指标
    
    Args:
        predictions: 预测文本列表
        
    Returns:
        多样性指标字典
    """
    # 计算不同n-gram的数量
    def get_ngrams(text: str, n: int) -> set:
        tokens = text.lower().split()
        return set([tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)])
    
    # 收集所有n-gram
    all_unigrams = set()
    all_bigrams = set()
    all_trigrams = set()
    
    for pred in predictions:
        all_unigrams.update(get_ngrams(pred, 1))
        all_bigrams.update(get_ngrams(pred, 2))
        all_trigrams.update(get_ngrams(pred, 3))
    
    # 计算distinct-n
    total_unigrams = sum(len(pred.split()) for pred in predictions)
    total_bigrams = sum(max(0, len(pred.split()) - 1) for pred in predictions)
    total_trigrams = sum(max(0, len(pred.split()) - 2) for pred in predictions)
    
    distinct_1 = len(all_unigrams) / max(total_unigrams, 1)
    distinct_2 = len(all_bigrams) / max(total_bigrams, 1)
    distinct_3 = len(all_trigrams) / max(total_trigrams, 1)
    
    # 平均长度
    avg_length = np.mean([len(pred.split()) for pred in predictions])
    
    return {
        "distinct-1": distinct_1,
        "distinct-2": distinct_2,
        "distinct-3": distinct_3,
        "avg_length": avg_length,
        "vocab_size": len(all_unigrams)
    }


def save_evaluation_results(results: Dict[str, Any], 
                          save_path: str,
                          predictions: List[str] = None,
                          references: List[List[str]] = None):
    """
    保存评估结果
    
    Args:
        results: 评估结果字典
        save_path: 保存路径
        predictions: 预测文本（可选）
        references: 参考文本（可选）
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # 准备保存的数据
    save_data = {
        "metrics": results,
        "timestamp": str(np.datetime64('now')),
        "num_samples": len(predictions) if predictions else None
    }
    
    # 如果提供了预测和参考文本，也保存样本
    if predictions and references:
        save_data["samples"] = []
        for i, (pred, refs) in enumerate(zip(predictions[:100], references[:100])):  # 只保存前100个样本
            save_data["samples"].append({
                "id": i,
                "prediction": pred,
                "references": refs
            })
    
    # 保存到JSON文件
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(save_data, f, indent=2, ensure_ascii=False)
    
    print(f"Evaluation results saved to {save_path}")


def print_metrics(metrics: Dict[str, float]):
    """
    打印格式化的评估指标
    
    Args:
        metrics: 评估指标字典
    """
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    
    # BLEU分数
    if any(key.startswith("BLEU") for key in metrics.keys()):
        print("\nBLEU Scores:")
        for key in ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "BLEU-avg"]:
            if key in metrics:
                print(f"  {key}: {metrics[key]:.4f}")
    
    # 其他主要指标
    main_metrics = ["CIDEr", "METEOR", "ROUGE-L", "SPICE"]
    if any(key in metrics for key in main_metrics):
        print("\nOther Metrics:")
        for key in main_metrics:
            if key in metrics:
                print(f"  {key}: {metrics[key]:.4f}")
    
    # 多样性指标
    diversity_metrics = ["distinct-1", "distinct-2", "distinct-3", "avg_length", "vocab_size"]
    if any(key in metrics for key in diversity_metrics):
        print("\nDiversity Metrics:")
        for key in diversity_metrics:
            if key in metrics:
                if key == "vocab_size":
                    print(f"  {key}: {int(metrics[key])}")
                else:
                    print(f"  {key}: {metrics[key]:.4f}")
    
    print("="*50)
