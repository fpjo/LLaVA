import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from typing import Dict, Any, Optional
import wandb
from tqdm import tqdm
import json
import time


class VLMTrainer:
    """
    视觉语言模型训练器
    """
    
    def __init__(self, 
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 config: Dict[str, Any],
                 optimizer: Optional[torch.optim.Optimizer] = None):
        """
        初始化训练器
        
        Args:
            model: VLM模型
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            config: 配置字典
            optimizer: 优化器（可选）
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        
        # 设备
        self.device = torch.device("cuda" if config.get("use_cuda", True) and torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        # 优化器
        if optimizer is None:
            self.optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=config.get("learning_rate", 2e-5),
                weight_decay=config.get("weight_decay", 0.01)
            )
        else:
            self.optimizer = optimizer
        
        # 学习率调度器
        num_training_steps = len(train_loader) * config.get("num_epochs", 10)
        warmup_steps = config.get("warmup_steps", 1000)
        
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=num_training_steps
        )
        
        # 混合精度
        self.use_amp = config.get("mixed_precision", True) and torch.cuda.is_available()
        if self.use_amp:
            self.scaler = torch.amp.GradScaler('cuda')
        
        # 训练配置
        self.num_epochs = config.get("num_epochs", 10)
        self.gradient_accumulation_steps = config.get("gradient_accumulation_steps", 4)
        self.max_grad_norm = config.get("max_grad_norm", 1.0)
        self.save_steps = config.get("save_steps", 1000)
        self.eval_steps = config.get("eval_steps", 5000)
        self.logging_steps = config.get("logging_steps", 100)
        self.output_dir = config.get("output_dir", "checkpoints")
        
        # 创建输出目录
        os.makedirs(self.output_dir, exist_ok=True)
        
        # wandb
        self.use_wandb = config.get("use_wandb", False)
        if self.use_wandb:
            wandb.init(
                project=config.get("wandb_project", "vlm-image-captioning"),
                name=config.get("run_name", "vlm_coco_caption"),
                config=config
            )
        
        # 训练状态
        self.global_step = 0
        self.current_epoch = 0
        self.best_val_loss = float("inf")
        self.training_logs = []
    
    def train(self):
        """开始训练"""
        print(f"Starting training for {self.num_epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")
        
        total_start_time = time.time()
        
        for epoch in range(self.current_epoch, self.num_epochs):
            print(f"\nEpoch {epoch + 1}/{self.num_epochs}")
            
            # 训练一个epoch
            train_loss = self._train_epoch(epoch)
            
            # 更新当前epoch
            self.current_epoch = epoch + 1
            
            # 验证
            val_loss = self._validate()
            
            # 记录日志
            epoch_log = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "learning_rate": self.scheduler.get_last_lr()[0]
            }
            self.training_logs.append(epoch_log)
            
            if self.use_wandb:
                wandb.log(epoch_log)
            
            print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            # 保存最佳模型
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self._save_model("best_model")
                print(f"New best model saved! Val Loss: {val_loss:.4f}")
            
            # 保存最新模型
            self._save_model(f"epoch_{epoch + 1}")
        
        total_time = time.time() - total_start_time
        print(f"\nTraining completed in {total_time:.2f} seconds")
        
        # 保存训练日志
        with open(os.path.join(self.output_dir, "training_logs.json"), "w") as f:
            json.dump(self.training_logs, f, indent=2)
        
        if self.use_wandb:
            wandb.finish()
    
    def _train_epoch(self, epoch: int) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        progress_bar = tqdm(self.train_loader, desc=f"Training Epoch {epoch + 1}")
        
        for step, batch in enumerate(progress_bar):
            # 移动到设备
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()}
            
            # 前向传播
            if self.use_amp:
                with torch.amp.autocast('cuda'):
                    outputs = self.model(
                        pixel_values=batch["pixel_values"],
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        labels=batch["labels"]
                    )
                    loss = outputs["loss"]
                    loss = loss / self.gradient_accumulation_steps
            else:
                outputs = self.model(
                    pixel_values=batch["pixel_values"],
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"]
                )
                loss = outputs["loss"]
                loss = loss / self.gradient_accumulation_steps
            
            # 反向传播
            if self.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            total_loss += loss.item()
            num_batches += 1
            
            # 梯度累积
            if (step + 1) % self.gradient_accumulation_steps == 0:
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                
                self.scheduler.step()
                self.optimizer.zero_grad()
                self.global_step += 1
                
                # 记录日志
                if self.global_step % self.logging_steps == 0:
                    current_loss = total_loss / num_batches * self.gradient_accumulation_steps
                    
                    log_data = {
                        "step": self.global_step,
                        "train_loss_step": current_loss,
                        "learning_rate": self.scheduler.get_last_lr()[0]
                    }
                    
                    if self.use_wandb:
                        wandb.log(log_data)
                
                # 验证
                if self.global_step % self.eval_steps == 0:
                    val_loss = self._validate()
                    print(f"Step {self.global_step}, Val Loss: {val_loss:.4f}")
                    self.model.train()  # 恢复训练模式
                
                # 保存检查点
                if self.global_step % self.save_steps == 0:
                    # self._save_model(f"step_{self.global_step}")
                    pass
            
            # 更新进度条
            avg_loss = total_loss / num_batches * self.gradient_accumulation_steps
            progress_bar.set_postfix({"loss": f"{avg_loss:.4f}"})
        
        return total_loss / num_batches * self.gradient_accumulation_steps
    
    def _validate(self) -> float:
        """验证模型"""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validating", leave=False):
                # 移动到设备
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # 前向传播
                if self.use_amp:
                    with torch.amp.autocast('cuda'):
                        outputs = self.model(
                            pixel_values=batch["pixel_values"],
                            input_ids=batch["input_ids"],
                            attention_mask=batch["attention_mask"],
                            labels=batch["labels"]
                        )
                else:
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
        return avg_loss
    
    def _save_model(self, name: str):
        """保存模型"""
        save_path = os.path.join(self.output_dir, name)
        self.model.save_pretrained(save_path)
        
        # 保存训练状态
        training_state = {
            "global_step": self.global_step,
            "current_epoch": self.current_epoch,
            "best_val_loss": self.best_val_loss,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "config": self.config
        }
        
        if self.use_amp:
            training_state["scaler_state_dict"] = self.scaler.state_dict()
        
        torch.save(training_state, os.path.join(save_path, "training_state.bin"))
    
    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点"""
        print(f"Loading checkpoint from: {checkpoint_path}")
        
        # 加载模型
        self.model = self.model.from_pretrained(checkpoint_path)
        self.model.to(self.device)
        
        # 加载训练状态
        state_path = os.path.join(checkpoint_path, "training_state.bin")
        if os.path.exists(state_path):
            print(f"Loading training state from: {state_path}")
            state = torch.load(state_path, map_location=self.device)
            
            # 打印状态信息
            print(f"State keys: {list(state.keys())}")
            
            self.global_step = state.get("global_step", 0)
            self.current_epoch = state.get("current_epoch", 0)
            self.best_val_loss = state.get("best_val_loss", float("inf"))
            
            if self.current_epoch == 0:
                import re
                epoch_match = re.search(r'epoch_(\d+)', checkpoint_path)
                if epoch_match:
                    inferred_epoch = int(epoch_match.group(1))
                    self.current_epoch = inferred_epoch
                    print(f"Inferred current epoch from path: {self.current_epoch}")
            
            print(f"Resuming from epoch {self.current_epoch}, step {self.global_step}")
            
            # 加载优化器状态
            if "optimizer_state_dict" in state:
                self.optimizer.load_state_dict(state["optimizer_state_dict"])
                print("✓ Optimizer state loaded")
            
            # 加载调度器状态
            if "scheduler_state_dict" in state:
                self.scheduler.load_state_dict(state["scheduler_state_dict"])
                print("✓ Scheduler state loaded")
            
            # 处理scaler状态
            if self.use_amp:
                if "scaler_state_dict" in state:
                    self.scaler.load_state_dict(state["scaler_state_dict"])
                    print("✓ GradScaler state loaded")
                else:
                    print("Warning: No scaler state found, reinitializing GradScaler")
                    self.scaler = torch.amp.GradScaler('cuda')
        else:
            print(f"Warning: No training state file found at {state_path}")
            print("Starting from scratch...")
