"""
LLM Trainer for efficient fine-tuning with advanced features.
Implements PEFT, gradient checkpointing, mixed precision, and comprehensive monitoring.
"""

import logging
import time
import os
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    get_scheduler
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    PeftModel
)
from accelerate import Accelerator
import wandb
from tqdm import tqdm
import numpy as np

from .metrics import MetricsTracker
from .callbacks import TrainingCallbacks
from ..utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)


class LLMTrainer:
    """
    Advanced LLM trainer with PEFT, gradient checkpointing, and comprehensive monitoring.
    
    Features:
    - Parameter Efficient Fine-Tuning (PEFT/LoRA)
    - Gradient checkpointing for memory efficiency
    - Mixed precision training (FP16/BF16)
    - Comprehensive metrics tracking
    - Early stopping and checkpointing
    - TensorBoard and WandB integration
    """
    
    def __init__(self, config: Dict[str, Any], model_path: Optional[str] = None):
        """
        Initialize the LLM trainer.
        
        Args:
            config: Training configuration
            model_path: Path to pre-trained model (optional)
        """
        self.config = config
        self.model_config = config.get("model", {})
        self.training_config = config.get("training", {})
        self.hardware_config = config.get("hardware", {})
        
        # Setup logging
        setup_logging(config.get("logging", {}))
        
        # Initialize accelerator
        self.accelerator = Accelerator(
            mixed_precision=self.hardware_config.get("mixed_precision", "fp16"),
            gradient_accumulation_steps=self.training_config.get("gradient_accumulation_steps", 1)
        )
        
        # Initialize model and tokenizer
        self.model, self.tokenizer = self._load_model_and_tokenizer(model_path)
        
        # Setup PEFT if enabled
        if self.model_config.get("use_peft", True):
            self.model = self._setup_peft()
        
        # Initialize metrics tracker
        self.metrics_tracker = MetricsTracker(config.get("evaluation", {}))
        
        # Initialize callbacks
        self.callbacks = TrainingCallbacks(config.get("checkpointing", {}))
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_metric = float('inf')
        self.training_stats = {
            "train_loss": [],
            "val_loss": [],
            "learning_rate": [],
            "epochs": []
        }
        
        logger.info("LLM Trainer initialized successfully")
    
    def _load_model_and_tokenizer(self, model_path: Optional[str] = None) -> tuple:
        """Load the base model and tokenizer."""
        base_model = self.model_config.get("base_model", "openai/gpt2")
        
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(base_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Load model
        if model_path and os.path.exists(model_path):
            logger.info(f"Loading model from {model_path}")
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16 if self.hardware_config.get("mixed_precision") == "fp16" else torch.float32,
                device_map="auto" if self.hardware_config.get("device") == "auto" else None
            )
        else:
            logger.info(f"Loading base model: {base_model}")
            model = AutoModelForCausalLM.from_pretrained(
                base_model,
                torch_dtype=torch.float16 if self.hardware_config.get("mixed_precision") == "fp16" else torch.float32,
                device_map="auto" if self.hardware_config.get("device") == "auto" else None
            )
        
        return model, tokenizer
    
    def _setup_peft(self) -> nn.Module:
        """Setup Parameter Efficient Fine-Tuning (PEFT)."""
        peft_config = self.model_config.get("peft_config", {})
        
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=peft_config.get("r", 64),
            lora_alpha=peft_config.get("lora_alpha", 16),
            lora_dropout=peft_config.get("lora_dropout", 0.1),
            bias=peft_config.get("bias", "none"),
            target_modules=["q_proj", "v_proj"]  # Target attention modules
        )
        
        model = get_peft_model(self.model, lora_config)
        model.print_trainable_parameters()
        
        logger.info("PEFT/LoRA setup completed")
        return model
    
    def prepare_dataloaders(self, train_dataset, val_dataset, test_dataset=None):
        """Prepare data loaders for training."""
        batch_size = self.training_config.get("batch_size", 4)
        num_workers = self.hardware_config.get("dataloader_num_workers", 8)
        
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=self.training_config.get("dataloader_pin_memory", True),
            drop_last=True
        )
        
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=self.training_config.get("eval_batch_size", batch_size),
            shuffle=False,
            num_workers=num_workers,
            pin_memory=self.training_config.get("dataloader_pin_memory", True)
        )
        
        test_dataloader = None
        if test_dataset is not None:
            test_dataloader = DataLoader(
                test_dataset,
                batch_size=self.training_config.get("eval_batch_size", batch_size),
                shuffle=False,
                num_workers=num_workers,
                pin_memory=self.training_config.get("dataloader_pin_memory", True)
            )
        
        # Prepare with accelerator
        self.train_dataloader, self.val_dataloader, self.test_dataloader = self.accelerator.prepare(
            train_dataloader, val_dataloader, test_dataloader
        )
        
        logger.info(f"Data loaders prepared: train={len(train_dataloader)}, val={len(val_dataloader)}")
    
    def setup_optimization(self):
        """Setup optimizer and scheduler."""
        # Optimizer
        optimizer_config = self.config.get("optimizer", {})
        optimizer_type = optimizer_config.get("type", "adamw")
        
        if optimizer_type == "adamw":
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=self.training_config.get("learning_rate", 2e-5),
                weight_decay=self.training_config.get("weight_decay", 0.01),
                betas=(optimizer_config.get("beta1", 0.9), optimizer_config.get("beta2", 0.999)),
                eps=optimizer_config.get("epsilon", 1e-8)
            )
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_type}")
        
        # Scheduler
        scheduler_config = self.config.get("scheduler", {})
        scheduler_type = scheduler_config.get("type", "cosine")
        
        total_steps = len(self.train_dataloader) * self.training_config.get("num_epochs", 3)
        warmup_steps = self.training_config.get("warmup_steps", 1000)
        
        self.scheduler = get_scheduler(
            scheduler_type,
            optimizer=self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        # Prepare with accelerator
        self.optimizer, self.scheduler = self.accelerator.prepare(
            self.optimizer, self.scheduler
        )
        
        logger.info(f"Optimization setup: {optimizer_type} optimizer, {scheduler_type} scheduler")
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        num_batches = len(self.train_dataloader)
        
        progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {epoch}")
        
        for batch_idx, batch in enumerate(progress_bar):
            # Forward pass
            outputs = self.model(**batch)
            loss = outputs.loss
            
            # Backward pass
            self.accelerator.backward(loss)
            
            # Gradient accumulation
            if (batch_idx + 1) % self.training_config.get("gradient_accumulation_steps", 1) == 0:
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                self.global_step += 1
            
            # Update metrics
            total_loss += loss.item()
            current_loss = total_loss / (batch_idx + 1)
            
            # Update progress bar
            progress_bar.set_postfix({
                "loss": f"{current_loss:.4f}",
                "lr": f"{self.scheduler.get_last_lr()[0]:.2e}"
            })
            
            # Log metrics
            if self.global_step % self.training_config.get("logging_steps", 100) == 0:
                self.metrics_tracker.log_metrics({
                    "train_loss": current_loss,
                    "learning_rate": self.scheduler.get_last_lr()[0],
                    "epoch": epoch,
                    "step": self.global_step
                })
            
            # Save checkpoint
            if self.global_step % self.training_config.get("save_steps", 5000) == 0:
                self.save_checkpoint(f"checkpoint_step_{self.global_step}")
        
        epoch_loss = total_loss / num_batches
        self.training_stats["train_loss"].append(epoch_loss)
        self.training_stats["learning_rate"].append(self.scheduler.get_last_lr()[0])
        self.training_stats["epochs"].append(epoch)
        
        return {"train_loss": epoch_loss}
    
    def evaluate(self, dataloader, split: str = "val") -> Dict[str, float]:
        """Evaluate the model."""
        self.model.eval()
        total_loss = 0
        num_batches = len(dataloader)
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc=f"Evaluating {split}"):
                outputs = self.model(**batch)
                loss = outputs.loss
                total_loss += loss.item()
        
        avg_loss = total_loss / num_batches
        perplexity = torch.exp(torch.tensor(avg_loss)).item()
        
        metrics = {
            f"{split}_loss": avg_loss,
            f"{split}_perplexity": perplexity
        }
        
        # Update metrics tracker
        self.metrics_tracker.log_metrics(metrics)
        
        return metrics
    
    def train(self, train_dataset, val_dataset, test_dataset=None):
        """Main training loop."""
        logger.info("Starting training...")
        
        # Prepare data loaders
        self.prepare_dataloaders(train_dataset, val_dataset, test_dataset)
        
        # Setup optimization
        self.setup_optimization()
        
        # Training loop
        num_epochs = self.training_config.get("num_epochs", 3)
        early_stopping_patience = self.config.get("early_stopping", {}).get("patience", 3)
        patience_counter = 0
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            
            # Train epoch
            train_metrics = self.train_epoch(epoch)
            
            # Evaluate
            val_metrics = self.evaluate(self.val_dataloader, "val")
            
            # Update best metric
            current_val_loss = val_metrics["val_loss"]
            if current_val_loss < self.best_metric:
                self.best_metric = current_val_loss
                patience_counter = 0
                self.save_checkpoint("best_model")
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= early_stopping_patience:
                logger.info(f"Early stopping triggered after {epoch + 1} epochs")
                break
            
            # Log epoch metrics
            epoch_metrics = {**train_metrics, **val_metrics}
            self.metrics_tracker.log_epoch_metrics(epoch_metrics, epoch)
            
            logger.info(f"Epoch {epoch + 1}/{num_epochs}: "
                       f"Train Loss: {train_metrics['train_loss']:.4f}, "
                       f"Val Loss: {val_metrics['val_loss']:.4f}")
        
        # Final evaluation on test set
        if test_dataset is not None:
            test_metrics = self.evaluate(self.test_dataloader, "test")
            logger.info(f"Final Test Loss: {test_metrics['test_loss']:.4f}")
        
        logger.info("Training completed!")
    
    def save_checkpoint(self, name: str):
        """Save model checkpoint."""
        checkpoint_dir = Path(self.config.get("checkpointing", {}).get("save_dir", "checkpoints"))
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint_path = checkpoint_dir / f"{name}.pt"
        
        # Save model state
        if self.accelerator.is_main_process:
            self.accelerator.save_state(checkpoint_path)
            
            # Save PEFT adapter if using PEFT
            if self.model_config.get("use_peft", True):
                adapter_path = checkpoint_dir / f"{name}_adapter"
                self.model.save_pretrained(adapter_path)
        
        logger.info(f"Checkpoint saved: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint_path = Path(checkpoint_path)
        
        if checkpoint_path.exists():
            self.accelerator.load_state(checkpoint_path)
            logger.info(f"Checkpoint loaded: {checkpoint_path}")
        else:
            logger.warning(f"Checkpoint not found: {checkpoint_path}")
    
    def get_training_stats(self) -> Dict[str, Any]:
        """Get training statistics."""
        return {
            "training_stats": self.training_stats,
            "best_metric": self.best_metric,
            "current_epoch": self.current_epoch,
            "global_step": self.global_step,
            "model_config": self.model_config,
            "training_config": self.training_config
        }
