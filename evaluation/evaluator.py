import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, List, Any, Tuple
from tqdm import tqdm
import os
import json
from .metrics import compute_all_metrics, compute_diversity_metrics, save_evaluation_results, print_metrics


class VLMEvaluator:
    """
    视觉语言模型评估器
    """
    
    def __init__(self, 
                 model: nn.Module,
                 test_loader: DataLoader,
                 config: Dict[str, Any]):
        """
        初始化评估器
        
        Args:
            model: VLM模型
            test_loader: 测试数据加载器
            config: 配置字典
        """
        self.model = model
        self.test_loader = test_loader
        self.config = config
        
        # 设备
        self.device = torch.device("cuda" if config.get("use_cuda", True) and torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        # 设置模型使用与训练时一致的prompt格式
        if hasattr(self.model, 'set_prompt_strategy'):
            self.model.set_prompt_strategy("training_style")
        
        # 生成配置
        self.max_generation_length = config.get("max_generation_length", 50)
        self.num_beams = config.get("num_beams", 4)
        self.do_sample = config.get("do_sample", False)
        self.temperature = config.get("temperature", 1.0)
        
        # 输出配置
        self.save_predictions = config.get("save_predictions", True)
        self.output_dir = config.get("output_dir", "evaluation_results")
        os.makedirs(self.output_dir, exist_ok=True)
    
    def evaluate(self) -> Dict[str, float]:
        """
        评估模型
        
        Returns:
            评估结果字典
        """
        print("Starting evaluation...")
        print(f"Device: {self.device}")
        print(f"Test samples: {len(self.test_loader.dataset)}")
        
        # 生成预测
        predictions, references, image_ids = self._generate_predictions()
        
        # 计算评估指标
        print("Computing evaluation metrics...")
        metrics = compute_all_metrics(predictions, references)
        
        # 计算多样性指标
        print("Computing diversity metrics...")
        diversity_metrics = compute_diversity_metrics(predictions)
        metrics.update(diversity_metrics)
        
        # 打印结果
        print_metrics(metrics)
        
        # 保存结果
        if self.save_predictions:
            results_path = os.path.join(self.output_dir, "evaluation_results.json")
            save_evaluation_results(
                results=metrics,
                save_path=results_path,
                predictions=predictions,
                references=references
            )
            
            # 保存详细预测结果
            self._save_detailed_predictions(predictions, references, image_ids)
        
        return metrics
    
    def _generate_predictions(self) -> Tuple[List[str], List[List[str]], List[int]]:
        """
        生成预测结果
        
        Returns:
            predictions: 预测文本列表
            references: 参考文本列表
            image_ids: 图像ID列表
        """
        self.model.eval()
        
        predictions = []
        references = []
        image_ids = []
        
        print("Generating predictions...")
        
        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc="Evaluating"):
                # 移动到设备
                pixel_values = batch["pixel_values"].to(self.device)
                batch_image_ids = batch["image_id"]
                batch_captions = batch["caption"]
                
                # 生成描述
                generated_captions = self.model.generate_caption(
                    pixel_values=pixel_values,
                    max_length=self.max_generation_length,
                    num_beams=self.num_beams,
                    do_sample=self.do_sample,
                    temperature=self.temperature
                )
                
                # 收集结果
                predictions.extend(generated_captions)
                
                # 为每个图像收集参考描述
                for img_id, caption in zip(batch_image_ids, batch_captions):
                    # 如果有COCO数据集对象，获取该图像的所有描述
                    if hasattr(self.test_loader.dataset, 'dataset') and hasattr(self.test_loader.dataset.dataset, 'coco'):
                        coco = self.test_loader.dataset.dataset.coco
                        img_id_int = int(img_id.item()) if hasattr(img_id, 'item') else int(img_id)
                        ann_ids = coco.getAnnIds(imgIds=img_id_int)
                        anns = coco.loadAnns(ann_ids)
                        ref_captions = [ann['caption'] for ann in anns]
                    else:
                        # 如果没有COCO对象，使用当前描述作为参考
                        ref_captions = [caption]
                    
                    references.append(ref_captions)
                    img_id_for_list = int(img_id.item()) if hasattr(img_id, 'item') else int(img_id)
                    image_ids.append(img_id_for_list)
        
        print(f"Generated {len(predictions)} predictions")
        return predictions, references, image_ids
    
    def _save_detailed_predictions(self, 
                                 predictions: List[str], 
                                 references: List[List[str]], 
                                 image_ids: List[int]):
        """
        保存详细的预测结果
        
        Args:
            predictions: 预测文本列表
            references: 参考文本列表
            image_ids: 图像ID列表
        """
        detailed_results = []
        
        for pred, refs, img_id in zip(predictions, references, image_ids):
            detailed_results.append({
                "image_id": img_id,
                "prediction": pred,
                "references": refs,
                "prediction_length": len(pred.split()),
                "num_references": len(refs)
            })
        
        # 保存详细结果
        detailed_path = os.path.join(self.output_dir, "detailed_predictions.json")
        with open(detailed_path, 'w', encoding='utf-8') as f:
            json.dump(detailed_results, f, indent=2, ensure_ascii=False)
        
        print(f"Detailed predictions saved to {detailed_path}")
        
        # 保存一些样本用于可视化
        sample_path = os.path.join(self.output_dir, "sample_predictions.txt")
        with open(sample_path, 'w', encoding='utf-8') as f:
            f.write("Sample Predictions\n")
            f.write("="*50 + "\n\n")
            
            for i, (pred, refs, img_id) in enumerate(zip(predictions[:20], references[:20], image_ids[:20])):
                f.write(f"Sample {i+1} (Image ID: {img_id})\n")
                f.write(f"Prediction: {pred}\n")
                f.write("References:\n")
                for j, ref in enumerate(refs):
                    f.write(f"  {j+1}. {ref}\n")
                f.write("\n" + "-"*30 + "\n\n")
        
        print(f"Sample predictions saved to {sample_path}")
    
    def evaluate_single_image(self, 
                            pixel_values: torch.Tensor, 
                            true_captions: List[str] = None) -> Dict[str, Any]:
        """
        评估单张图像
        
        Args:
            pixel_values: 图像像素值
            true_captions: 真实描述（可选）
            
        Returns:
            评估结果
        """
        self.model.eval()
        
        with torch.no_grad():
            pixel_values = pixel_values.to(self.device)
            if pixel_values.dim() == 3:
                pixel_values = pixel_values.unsqueeze(0)
            
            # 生成描述
            generated_captions = self.model.generate_caption(
                pixel_values=pixel_values,
                max_length=self.max_generation_length,
                num_beams=self.num_beams,
                do_sample=self.do_sample,
                temperature=self.temperature
            )
            
            prediction = generated_captions[0]
            
            result = {
                "prediction": prediction,
                "prediction_length": len(prediction.split())
            }
            
            # 如果提供了真实描述，计算指标
            if true_captions:
                metrics = compute_all_metrics([prediction], [true_captions])
                result["metrics"] = metrics
                result["references"] = true_captions
            
            return result
    
    def compute_loss(self) -> float:
        """
        计算测试集上的损失
        
        Returns:
            平均损失
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        print("Computing test loss...")
        
        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc="Computing loss"):
                # 移动到设备
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # 前向传播
                outputs = self.model(
                    pixel_values=batch["pixel_values"],
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"]
                )
                
                loss = outputs["loss"]
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        print(f"Test Loss: {avg_loss:.4f}")
        
        return avg_loss


def create_evaluator(model: nn.Module, 
                    test_loader: DataLoader, 
                    config: Dict[str, Any]) -> VLMEvaluator:
    """
    创建评估器
    
    Args:
        model: VLM模型
        test_loader: 测试数据加载器
        config: 配置字典
        
    Returns:
        VLMEvaluator实例
    """
    return VLMEvaluator(model, test_loader, config)
