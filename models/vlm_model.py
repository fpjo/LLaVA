import torch
import torch.nn as nn
from typing import Dict, Any, Optional, List
from .vision_encoder import get_vision_encoder
from .language_model import get_language_model
from .connector import get_connector


class VisionLanguageModel(nn.Module):
    """
    完整的视觉语言模型
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        
        self.config = config
        
        # 初始化组件
        self.vision_encoder = get_vision_encoder(config)
        self.language_model = get_language_model(config)
        
        # 获取隐藏层大小
        vision_hidden_size = self.vision_encoder.get_hidden_size()
        language_hidden_size = self.language_model.get_hidden_size()
        
        # 初始化连接器
        self.connector = get_connector(
            config=config,
            vision_hidden_size=vision_hidden_size,
            language_hidden_size=language_hidden_size
        )
        
        # 特殊token
        self.vision_token = config.get("vision_token", "<vision>")
        self.start_token = "<s>"
        self.end_token = "</s>"
        
        # 添加特殊token到分词器
        special_tokens = [self.vision_token]
        self.language_model.tokenizer.add_special_tokens({
            'additional_special_tokens': special_tokens
        })
        self.language_model.language_model.resize_token_embeddings(
            len(self.language_model.tokenizer), mean_resizing=False
        )
        
        self.vision_token_id = self.language_model.tokenizer.convert_tokens_to_ids(self.vision_token)
    
    def forward(self, 
                pixel_values: torch.Tensor,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                labels: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        前向传播
        
        Args:
            pixel_values: 图像像素值
            input_ids: 文本token ids
            attention_mask: 注意力掩码
            labels: 标签（用于计算损失）
            
        Returns:
            包含logits和loss的字典
        """
        # 编码图像
        vision_features = self.vision_encoder(pixel_values)  # [B, vision_hidden]
        
        # 连接器映射
        language_features = self.connector(vision_features)  # [B, language_hidden] or [B, num_queries, language_hidden]
        
        # 处理文本输入
        batch_size = input_ids.size(0)
        device = input_ids.device
        
        # 找到vision token的位置
        vision_token_positions = (input_ids == self.vision_token_id)
        
        if vision_token_positions.any():
            # 替换vision token为视觉特征
            # 这里简化处理，将视觉特征加入到输入嵌入中
            inputs_embeds = self.language_model.language_model.get_input_embeddings()(input_ids)
            
            # 如果连接器输出多个查询
            if language_features.dim() == 3:
                # 平均池化或取第一个查询
                language_features = language_features.mean(dim=1)  # [B, language_hidden]
            
            # 确保数据类型一致
            language_features = language_features.to(inputs_embeds.dtype)
            
            # 替换vision token位置的嵌入
            for i in range(batch_size):
                vision_positions = vision_token_positions[i]
                if vision_positions.any():
                    inputs_embeds[i, vision_positions] = language_features[i].unsqueeze(0).expand(
                        vision_positions.sum(), -1
                    )
            
            # 使用嵌入进行前向传播
            outputs = self.language_model.language_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                labels=labels
            )
        else:
            # 没有vision token，直接使用语言模型
            outputs = self.language_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            outputs = {
                "logits": outputs["logits"],
                "loss": outputs["loss"]
            }
        
        return {
            "logits": outputs.logits if hasattr(outputs, 'logits') else outputs["logits"],
            "loss": outputs.loss if hasattr(outputs, 'loss') else outputs.get("loss")
        }
    
    def generate_caption(self, 
                        pixel_values: torch.Tensor,
                        max_length: int = 50,
                        num_beams: int = 4,
                        do_sample: bool = False,
                        temperature: float = 1.0) -> List[str]:
        self.eval()
        batch_size = pixel_values.size(0)
        device = pixel_values.device
        
        # 编码图像
        with torch.no_grad():
            vision_features = self.vision_encoder(pixel_values)
            language_features = self.connector(vision_features)
            
            if language_features.dim() == 3:
                pass
            elif language_features.dim() == 2:
                language_features = language_features.unsqueeze(1)
            else:
                raise ValueError(f"Unexpected language_features shape: {language_features.shape}")
                    
       
        prompt = f"USER: {self.vision_token}\nDescribe the image in detail.\nASSISTANT:"
        input_ids = self.language_model.tokenizer.encode(
            prompt, return_tensors="pt", add_special_tokens=False
        ).to(device)
        input_ids = input_ids.expand(batch_size, -1)
        
        attention_mask = torch.ones_like(input_ids)
        
        inputs_embeds = self.language_model.language_model.get_input_embeddings()(input_ids)
        
        language_features = language_features.to(inputs_embeds.dtype)
        
        vision_token_positions = (input_ids == self.vision_token_id)
        
        for i in range(batch_size):
            vision_positions = vision_token_positions[i]
            if vision_positions.any():
                if language_features.dim() == 3:
                    # 处理多序列情况
                    if language_features.shape[1] == 1:
                        vision_embeds = language_features[i, 0, :].unsqueeze(0)
                    else:
                        # 使用平均池化
                        vision_embeds = language_features[i].mean(dim=0, keepdim=True)
                else:
                    # 二维情况
                    vision_embeds = language_features[i].unsqueeze(0)
                
                # 替换vision token位置的嵌入
                inputs_embeds[i, vision_positions] = vision_embeds.expand(
                    vision_positions.sum(), -1
                )
            else:
                print(f"Warning: No vision tokens found in input_ids for batch {i}")
                print(f"Debug: input_ids[{i}] = {input_ids[i]}")
                print(f"Debug: Decoded: '{self.language_model.tokenizer.decode(input_ids[i])}')")
        
        # 生成
        with torch.no_grad():
            from transformers import GenerationConfig
            gen_config = GenerationConfig(
                max_length=max_length,
                num_beams=num_beams,
                do_sample=do_sample,
                temperature=temperature if do_sample else 1.0,
                pad_token_id=self.language_model.tokenizer.pad_token_id,
                eos_token_id=self.language_model.tokenizer.eos_token_id,
            )
            
            original_config = self.language_model.language_model.generation_config
            self.language_model.language_model.generation_config = gen_config
            
            try:
                outputs = self.language_model.language_model.generate(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                )
            finally:
                self.language_model.language_model.generation_config = original_config
        
        # 解码生成的文本
        captions = []
        for i, output in enumerate(outputs):
            # 跳过输入部分
            generated_ids = output[input_ids.size(1):]
            
            # 解码生成的文本
            full_caption = self.language_model.tokenizer.decode(
                generated_ids, skip_special_tokens=True
            ).strip()
            
            # 清理输出：移除可能的额外提示信息
            caption = full_caption
            
            # 如果包含ASSISTANT:标记，提取其后的内容
            if "ASSISTANT:" in caption:
                caption = caption.split("ASSISTANT:")[-1].strip()
            
            # 移除可能的结束标记
            if caption.endswith("</s>"):
                caption = caption[:-4].strip()
            if caption.endswith("<|im_end|>"):
                caption = caption[:-10].strip()
            
            # 确保首字母大写
            if caption and not caption[0].isupper():
                caption = caption[0].upper() + caption[1:]
            
            # 如果仍然为空或过短，提供默认描述
            if not caption or len(caption.strip()) < 3:
                print(f"Warning: Generated caption too short or empty for batch {i}")
                print(f"Raw generated text: '{full_caption}'")
                caption = "An image showing various objects and scenes."
            
            captions.append(caption)
        
        return captions
    
    def save_pretrained(self, save_directory: str):
        import os
        os.makedirs(save_directory, exist_ok=True)
        
        # 保存整个模型状态
        torch.save({
            'model_state_dict': self.state_dict(),
            'config': self.config
        }, os.path.join(save_directory, 'pytorch_model.bin'))
        
        # 保存配置
        import json
        with open(os.path.join(save_directory, 'config.json'), 'w') as f:
            json.dump(self.config, f, indent=2)
    
    @classmethod
    def from_pretrained(cls, model_path: str):
        import os
        import json
        
        # 加载配置
        config_path = os.path.join(model_path, 'config.json')
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        # 创建模型实例（这将自动设置特殊token）
        model = cls(config)
        
        # 加载权重
        checkpoint_path = os.path.join(model_path, 'pytorch_model.bin')
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        
        # 如果是新版本的保存格式
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            # 旧版本直接保存的state_dict
            model.load_state_dict(checkpoint)
        
        return model
    
    def set_prompt_strategy(self, strategy: str = "training_style"):
        self.prompt_strategy = "training_style"
        print(f"Prompt strategy set to: training_style")


def create_vlm_model(config: Dict[str, Any]) -> VisionLanguageModel:

    return VisionLanguageModel(config)
