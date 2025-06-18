import torch
import torch.nn as nn
import warnings
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    LlamaForCausalLM, LlamaTokenizer,
    Qwen2ForCausalLM, AutoConfig
)
from typing import Dict, Any, Optional, Union
from peft import LoraConfig, get_peft_model

# 过滤transformers库的相关警告
warnings.filterwarnings("ignore", message=".*loss_type.*")
warnings.filterwarnings("ignore", message=".*fan_in_fan_out.*")
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")


class LanguageModel(nn.Module):
    """
    语言模型包装器，支持LLaMA、Qwen等模型
    """
    
    def __init__(self, 
                 model_name: str = "microsoft/DialoGPT-small",
                 use_lora: bool = True,
                 lora_rank: int = 8,
                 freeze_llm: bool = True):
        super().__init__()
        
        self.model_name = model_name
        self.use_lora = use_lora
        
        # 加载分词器
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        except:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        
        # 设置pad_token
        if self.tokenizer.pad_token is None:
            if self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        
        # 加载语言模型
        try:
            self.language_model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float32,  # 使用float32避免数据类型问题
                device_map="auto" if torch.cuda.is_available() else None,
                trust_remote_code=True
            )
        except Exception as e:
            print(f"Failed to load {model_name}, using DialoGPT-small instead: {e}")
            self.language_model = AutoModelForCausalLM.from_pretrained(
                "microsoft/DialoGPT-small",
                torch_dtype=torch.float32
            )
        
        # 调整嵌入层大小
        self.language_model.resize_token_embeddings(len(self.tokenizer), mean_resizing=False)
        
        # 获取隐藏层大小
        self.hidden_size = self.language_model.config.hidden_size
        
        # 冻结语言模型参数
        if freeze_llm:
            for param in self.language_model.parameters():
                param.requires_grad = False
        
        # 应用LoRA
        if use_lora and freeze_llm:
            lora_config = LoraConfig(
                r=lora_rank,
                lora_alpha=32,
                target_modules=self._get_lora_target_modules(),
                lora_dropout=0.1,
                bias="none",
                task_type="CAUSAL_LM",
                fan_in_fan_out=True
            )
            self.language_model = get_peft_model(self.language_model, lora_config)
        
        # 清理生成配置，移除不支持的参数
        if hasattr(self.language_model, 'generation_config'):
            gen_config = self.language_model.generation_config
            # 移除可能不支持的参数
            if hasattr(gen_config, 'top_p'):
                delattr(gen_config, 'top_p')
            if hasattr(gen_config, 'top_k'):
                delattr(gen_config, 'top_k')
    
    def _get_lora_target_modules(self):
        """获取LoRA目标模块"""
        if "llama" in self.model_name.lower():
            return ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        elif "qwen" in self.model_name.lower():
            return ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        elif "dialogpt" in self.model_name.lower() or "gpt" in self.model_name.lower():
            # DialoGPT/GPT模型使用c_attn层
            return ["c_attn"]
        else:
            # 动态检查模型结构来确定目标模块
            target_modules = []
            for name, module in self.language_model.named_modules():
                if isinstance(module, torch.nn.Linear) and any(keyword in name.lower() for keyword in ['attn', 'attention', 'q_proj', 'v_proj', 'k_proj']):
                    # 提取模块名称的最后一部分
                    module_name = name.split('.')[-1]
                    if module_name not in target_modules:
                        target_modules.append(module_name)
            
            # 如果没有找到，使用默认的
            if not target_modules:
                target_modules = ["c_attn", "c_proj"]
            
            return target_modules
    
    def forward(self, 
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                vision_features: Optional[torch.Tensor] = None,
                labels: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        前向传播
        
        Args:
            input_ids: 输入token ids
            attention_mask: 注意力掩码
            vision_features: 视觉特征（可选）
            labels: 标签（用于计算损失）
            
        Returns:
            包含logits和loss的字典
        """
        outputs = self.language_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        return {
            "logits": outputs.logits,
            "loss": outputs.loss if labels is not None else None
        }
    
    def generate(self, 
                 input_ids: torch.Tensor,
                 attention_mask: torch.Tensor,
                 max_length: int = 50,
                 num_beams: int = 4,
                 do_sample: bool = False,
                 temperature: float = 1.0) -> torch.Tensor:
        """
        生成文本
        
        Args:
            input_ids: 输入token ids
            attention_mask: 注意力掩码
            max_length: 最大生成长度
            num_beams: beam search数量
            do_sample: 是否采样
            temperature: 温度参数
            
        Returns:
            生成的token ids
        """
        with torch.no_grad():
            # 构建生成参数字典，只包含必要参数
            generate_kwargs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "max_length": max_length,
                "num_beams": num_beams,
                "do_sample": do_sample,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id
            }
            
            # 只在需要采样时添加temperature
            if do_sample:
                generate_kwargs["temperature"] = temperature
                
            outputs = self.language_model.generate(**generate_kwargs)
        return outputs
    
    def get_hidden_size(self) -> int:
        """返回隐藏层大小"""
        return self.hidden_size


def get_language_model(config: Dict[str, Any]) -> LanguageModel:
    """
    根据配置创建语言模型
    
    Args:
        config: 配置字典
        
    Returns:
        LanguageModel实例
    """
    return LanguageModel(
        model_name=config.get("language_model_name", "microsoft/DialoGPT-small"),
        use_lora=config.get("use_lora", True),
        lora_rank=config.get("lora_rank", 8),
        freeze_llm=config.get("freeze_llm", True)
    )
