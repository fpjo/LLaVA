import torch
import torch.nn as nn
from transformers import (
    ResNetModel, ViTModel, SwinModel,
    AutoImageProcessor, AutoConfig
)
from typing import Dict, Any, Optional


class VisionEncoder(nn.Module):
    """
    视觉编码器，支持ResNet和ViT等预训练模型
    """
    
    def __init__(self, 
                 model_name: str = "microsoft/resnet-50",
                 freeze_backbone: bool = True,
                 use_fast_image_processor: bool = True):
        super().__init__()
        
        self.model_name = model_name
        self.freeze_backbone = freeze_backbone
        
        # 加载预训练模型
        if "resnet" in model_name.lower():
            self.vision_model = ResNetModel.from_pretrained(model_name)
            self.hidden_size = self.vision_model.config.hidden_sizes[-1]
        elif "vit" in model_name.lower():
            self.vision_model = ViTModel.from_pretrained(model_name)
            self.hidden_size = self.vision_model.config.hidden_size
        elif "swin" in model_name.lower():
            self.vision_model = SwinModel.from_pretrained(model_name)
            self.hidden_size = self.vision_model.config.hidden_size
        else:
            raise ValueError(f"Unsupported vision model: {model_name}")
        
        # 加载图像处理器
        self.image_processor = AutoImageProcessor.from_pretrained(
            model_name, 
            use_fast=use_fast_image_processor
        )
        
        # 冻结主干网络
        if freeze_backbone:
            for param in self.vision_model.parameters():
                param.requires_grad = False
    
    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            pixel_values: 图像像素值 [batch_size, channels, height, width]
            
        Returns:
            vision_features: 视觉特征 [batch_size, hidden_size]
        """
        outputs = self.vision_model(pixel_values=pixel_values)
        
        if "resnet" in self.model_name.lower():
            # ResNet返回pooler_output，形状为[B, C, H, W]，需要展平
            vision_features = outputs.pooler_output
            if vision_features.dim() == 4:
                # 将[B, C, H, W]展平为[B, C*H*W]，但通常H=W=1，所以是[B, C]
                vision_features = vision_features.view(vision_features.size(0), -1)
        else:
            # ViT返回pooler_output，通常已经是[B, hidden_size]
            vision_features = outputs.pooler_output
            if vision_features.dim() > 2:
                vision_features = vision_features.view(vision_features.size(0), -1)
        
        return vision_features
    
    def get_hidden_size(self) -> int:
        """返回特征维度"""
        return self.hidden_size


def get_vision_encoder(config: Dict[str, Any]) -> VisionEncoder:
    """
    根据配置创建视觉编码器
    
    Args:
        config: 配置字典
        
    Returns:
        VisionEncoder实例
    """
    return VisionEncoder(
        model_name=config.get("vision_model_name", "microsoft/resnet-50"),
        freeze_backbone=config.get("freeze_vision_backbone", True),
        use_fast_image_processor=config.get("use_fast_image_processor", True)
    )
