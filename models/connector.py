import torch
import torch.nn as nn
from typing import Dict, Any


class MLPConnector(nn.Module):
    """
    MLP连接器，将视觉特征映射到语言模型输入空间
    """
    
    def __init__(self, 
                 vision_hidden_size: int,
                 language_hidden_size: int,
                 hidden_size: int = 512,
                 num_layers: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        
        self.vision_hidden_size = vision_hidden_size
        self.language_hidden_size = language_hidden_size
        
        layers = []
        
        # 输入层
        layers.append(nn.Linear(vision_hidden_size, hidden_size))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        
        # 隐藏层
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
        
        # 输出层
        if num_layers > 1:
            layers.append(nn.Linear(hidden_size, language_hidden_size))
        else:
            # 单层情况
            layers = [nn.Linear(vision_hidden_size, language_hidden_size)]
        
        self.connector = nn.Sequential(*layers)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, vision_features: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            vision_features: 视觉特征 [batch_size, vision_hidden_size]
            
        Returns:
            language_features: 语言特征 [batch_size, language_hidden_size]
        """
        return self.connector(vision_features)


class AttentionConnector(nn.Module):
    """
    基于注意力机制的连接器
    """
    
    def __init__(self,
                 vision_hidden_size: int,
                 language_hidden_size: int,
                 num_queries: int = 32,
                 num_heads: int = 8):
        super().__init__()
        
        self.num_queries = num_queries
        self.num_heads = num_heads
        
        # 查询向量
        self.query_embeddings = nn.Parameter(
            torch.randn(num_queries, language_hidden_size)
        )
        
        # 注意力层
        self.attention = nn.MultiheadAttention(
            embed_dim=language_hidden_size,
            num_heads=num_heads,
            batch_first=True
        )
        
        # 投影层
        self.vision_proj = nn.Linear(vision_hidden_size, language_hidden_size)
        self.output_proj = nn.Linear(language_hidden_size, language_hidden_size)
        
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        nn.init.xavier_uniform_(self.query_embeddings)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, vision_features: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            vision_features: 视觉特征 [batch_size, vision_hidden_size]
            
        Returns:
            language_features: 语言特征 [batch_size, num_queries, language_hidden_size]
        """
        batch_size = vision_features.size(0)
        
        # 投影视觉特征
        vision_features = self.vision_proj(vision_features)  # [B, lang_hidden]
        vision_features = vision_features.unsqueeze(1)  # [B, 1, lang_hidden]
        
        # 扩展查询
        queries = self.query_embeddings.unsqueeze(0).expand(batch_size, -1, -1)  # [B, num_queries, lang_hidden]
        
        # 注意力机制
        output, _ = self.attention(
            query=queries,
            key=vision_features,
            value=vision_features
        )
        
        # 输出投影
        output = self.output_proj(output)
        
        return output


def get_connector(config: Dict[str, Any], 
                  vision_hidden_size: int, 
                  language_hidden_size: int) -> nn.Module:
    """
    根据配置创建连接器
    
    Args:
        config: 配置字典
        vision_hidden_size: 视觉特征维度
        language_hidden_size: 语言特征维度
        
    Returns:
        连接器模块
    """
    connector_type = config.get("connector_type", "mlp")
    
    if connector_type == "mlp":
        return MLPConnector(
            vision_hidden_size=vision_hidden_size,
            language_hidden_size=language_hidden_size,
            hidden_size=config.get("connector_hidden_size", 512),
            num_layers=config.get("connector_num_layers", 2),
            dropout=config.get("connector_dropout", 0.1)
        )
    elif connector_type == "attention":
        return AttentionConnector(
            vision_hidden_size=vision_hidden_size,
            language_hidden_size=language_hidden_size,
            num_queries=config.get("connector_num_queries", 32),
            num_heads=config.get("connector_num_heads", 8)
        )
    else:
        raise ValueError(f"Unsupported connector type: {connector_type}")
