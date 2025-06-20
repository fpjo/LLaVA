import torch
import torch.nn as nn
from transformers import (
    ResNetModel, ViTModel, 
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

        outputs = self.vision_model(pixel_values=pixel_values)
        
        if "resnet" in self.model_name.lower():
            vision_features = outputs.pooler_output
            if vision_features.dim() == 4:
                vision_features = vision_features.view(vision_features.size(0), -1)
        else:
            vision_features = outputs.pooler_output
            if vision_features.dim() > 2:
                vision_features = vision_features.view(vision_features.size(0), -1)
        
        return vision_features
    
    def get_hidden_size(self) -> int:
        return self.hidden_size


def get_vision_encoder(config: Dict[str, Any]) -> VisionEncoder:

    return VisionEncoder(
        model_name=config.get("vision_model_name", "microsoft/resnet-50"),
        freeze_backbone=config.get("freeze_vision_backbone", True),
        use_fast_image_processor=config.get("use_fast_image_processor", True)
    )
