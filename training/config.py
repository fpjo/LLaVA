# 模型配置
MODEL_CONFIG = {
    # 视觉编码器
    "vision_model_name": "google/vit-base-patch16-224",  
    # "vision_model_name": "microsoft/resnet-50",
    "freeze_vision_backbone": True,
    "use_fast_image_processor": True,  # 使用快速图像处理器
    
    # 语言模型
    "language_model_name": "Qwen/Qwen3-0.6B-Base", 
    # "language_model_name": "microsoft/DialoGPT-small",
    "freeze_llm": True,
    "use_lora": True,
    "lora_rank": 8,
    
    # 连接器
    "connector_type": "mlp",  # 或 "attention"
    "connector_hidden_size": 512,
    "connector_num_layers": 2,
    "connector_dropout": 0.1,
    "connector_num_queries": 32,
    "connector_num_heads": 8,
    
    # 特殊token
    "vision_token": "<vision>",
}

# 数据配置
DATA_CONFIG = {
    "data_dir": "data/coco",
    "max_length": 128,
    "batch_size": 16,
    "num_workers": 4,
    "vision_token": "<vision>",
}

# 训练配置
TRAINING_CONFIG = {
    "num_epochs": 10,
    "learning_rate": 2e-5,
    "weight_decay": 0.01,
    "warmup_steps": 1000,
    "gradient_accumulation_steps": 4,
    "max_grad_norm": 1.0,
    "save_steps": 1000,
    "eval_steps": 5000,
    "logging_steps": 100,
    "save_total_limit": 3,
    "output_dir": "checkpoints",
    "run_name": "vlm_coco_caption",
    "seed": 42,
    "training_stage": "connector",  # 添加训练阶段配置
}

# 评估配置
EVAL_CONFIG = {
    "max_generation_length": 50,
    "num_beams": 4,
    "do_sample": False,
    "temperature": 1.0,
    "eval_batch_size": 32,
    "save_predictions": True,
}

# 硬件配置
HARDWARE_CONFIG = {
    "use_cuda": True,
    "mixed_precision": False,  # 禁用混合精度训练以避免scaler问题
    "dataloader_pin_memory": True,
    "compile_model": False,  # PyTorch 2.0 compile
}

# 日志配置
LOGGING_CONFIG = {
    "use_wandb": False,
    "wandb_project": "vlm-image-captioning",
    "log_level": "INFO",
}

# 默认完整配置
DEFAULT_CONFIG = {
    **MODEL_CONFIG,
    **DATA_CONFIG,
    **TRAINING_CONFIG,
    **EVAL_CONFIG,
    **HARDWARE_CONFIG,
    **LOGGING_CONFIG,
}


def _flatten_yaml_config(yaml_config: dict) -> dict:
    flat_config = {}
    
    for section, section_config in yaml_config.items():
        if isinstance(section_config, dict):
            flat_config.update(section_config)
        else:
            flat_config[section] = section_config
    
    return flat_config


def get_config_from_args(args) -> dict:
    config = DEFAULT_CONFIG.copy()
    
    # 更新配置
    if hasattr(args, 'config_file') and args.config_file:
        import yaml
        with open(args.config_file, 'r') as f:
            file_config = yaml.safe_load(f)
        flat_config = _flatten_yaml_config(file_config)
        config.update(flat_config)
    
    # 从命令行参数更新
    if hasattr(args, 'batch_size') and args.batch_size:
        config['batch_size'] = args.batch_size
    
    if hasattr(args, 'learning_rate') and args.learning_rate:
        config['learning_rate'] = args.learning_rate
    
    if hasattr(args, 'num_epochs') and args.num_epochs:
        config['num_epochs'] = args.num_epochs
    
    if hasattr(args, 'output_dir') and args.output_dir:
        config['output_dir'] = args.output_dir
    
    return config


def validate_config(config: dict) -> dict:

    import torch
    
    # 检查GPU可用性
    if config.get('use_cuda', True) and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        config['use_cuda'] = False
        config['mixed_precision'] = False
    
    # 调整批次大小
    if config.get('use_cuda', False):
        gpu_memory = torch.cuda.get_device_properties(0).total_memory
        if gpu_memory < 8e9:  # 小于8GB
            print("Limited GPU memory detected, reducing batch size")
            config['batch_size'] = min(config['batch_size'], 8)
            config['gradient_accumulation_steps'] = max(
                config['gradient_accumulation_steps'], 8
            )
    
    return config
