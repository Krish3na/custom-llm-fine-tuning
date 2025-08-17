"""
Logging utilities for the Custom LLM Fine-Tuning Pipeline.
Implements comprehensive logging with TensorBoard and other monitoring tools.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Dict, Any, Optional
import yaml
import json
from datetime import datetime

# TensorBoard imports
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False

# WandB imports
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


def setup_logging(config: Dict[str, Any]) -> None:
    """
    Setup comprehensive logging for the pipeline.
    
    Args:
        config: Logging configuration dictionary
    """
    log_level = config.get("log_level", "INFO")
    log_dir = config.get("log_dir", "logs")
    tensorboard_enabled = config.get("tensorboard", True)
    wandb_enabled = config.get("wandb", False)
    
    # Create log directory
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    
    # Setup basic logging
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(f"{log_dir}/pipeline.log"),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    # Setup TensorBoard if enabled
    if tensorboard_enabled and TENSORBOARD_AVAILABLE:
        tensorboard_dir = f"{log_dir}/tensorboard"
        Path(tensorboard_dir).mkdir(parents=True, exist_ok=True)
        logging.info(f"TensorBoard logging enabled: {tensorboard_dir}")
    
    # Setup WandB if enabled
    if wandb_enabled and WANDB_AVAILABLE:
        try:
            wandb.init(project="llm-finetune-pipeline")
            logging.info("WandB logging enabled")
        except Exception as e:
            logging.warning(f"Failed to initialize WandB: {e}")
    
    logging.info("Logging setup completed")


class MetricsLogger:
    """
    Comprehensive metrics logger supporting multiple backends.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize metrics logger.
        
        Args:
            config: Logging configuration
        """
        self.config = config
        self.log_dir = config.get("log_dir", "logs")
        self.tensorboard_enabled = config.get("tensorboard", True)
        self.wandb_enabled = config.get("wandb", False)
        
        # Initialize TensorBoard
        self.tensorboard_writer = None
        if self.tensorboard_enabled and TENSORBOARD_AVAILABLE:
            tensorboard_dir = f"{self.log_dir}/tensorboard"
            Path(tensorboard_dir).mkdir(parents=True, exist_ok=True)
            self.tensorboard_writer = SummaryWriter(tensorboard_dir)
        
        # Initialize WandB
        if self.wandb_enabled and WANDB_AVAILABLE:
            try:
                wandb.init(project="llm-finetune-pipeline")
            except Exception as e:
                logging.warning(f"Failed to initialize WandB: {e}")
        
        # Metrics storage
        self.metrics_history = []
    
    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        """
        Log metrics to all enabled backends.
        
        Args:
            metrics: Dictionary of metrics to log
            step: Current step number
        """
        timestamp = datetime.now().isoformat()
        
        # Store in history
        self.metrics_history.append({
            "timestamp": timestamp,
            "step": step,
            "metrics": metrics.copy()
        })
        
        # Log to TensorBoard
        if self.tensorboard_writer:
            for name, value in metrics.items():
                self.tensorboard_writer.add_scalar(name, value, step or 0)
        
        # Log to WandB
        if self.wandb_enabled and WANDB_AVAILABLE:
            try:
                wandb.log(metrics, step=step)
            except Exception as e:
                logging.warning(f"Failed to log to WandB: {e}")
        
        # Log to console
        metrics_str = ", ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
        logging.info(f"Metrics (step {step}): {metrics_str}")
    
    def log_hyperparameters(self, hyperparams: Dict[str, Any]) -> None:
        """
        Log hyperparameters.
        
        Args:
            hyperparams: Dictionary of hyperparameters
        """
        # Log to TensorBoard
        if self.tensorboard_writer:
            self.tensorboard_writer.add_hparams(hyperparams, {})
        
        # Log to WandB
        if self.wandb_enabled and WANDB_AVAILABLE:
            try:
                wandb.config.update(hyperparams)
            except Exception as e:
                logging.warning(f"Failed to log hyperparameters to WandB: {e}")
        
        # Save to file
        hyperparams_path = f"{self.log_dir}/hyperparameters.yaml"
        with open(hyperparams_path, 'w') as f:
            yaml.dump(hyperparams, f, default_flow_style=False)
        
        logging.info(f"Hyperparameters logged to {hyperparams_path}")
    
    def log_model_graph(self, model, input_tensor) -> None:
        """
        Log model graph to TensorBoard.
        
        Args:
            model: PyTorch model
            input_tensor: Sample input tensor
        """
        if self.tensorboard_writer:
            try:
                self.tensorboard_writer.add_graph(model, input_tensor)
                logging.info("Model graph logged to TensorBoard")
            except Exception as e:
                logging.warning(f"Failed to log model graph: {e}")
    
    def log_text(self, tag: str, text: str, step: Optional[int] = None) -> None:
        """
        Log text to TensorBoard.
        
        Args:
            tag: Tag for the text
            text: Text to log
            step: Current step number
        """
        if self.tensorboard_writer:
            self.tensorboard_writer.add_text(tag, text, step or 0)
    
    def log_histogram(self, tag: str, values, step: Optional[int] = None) -> None:
        """
        Log histogram to TensorBoard.
        
        Args:
            tag: Tag for the histogram
            values: Values to create histogram from
            step: Current step number
        """
        if self.tensorboard_writer:
            self.tensorboard_writer.add_histogram(tag, values, step or 0)
    
    def save_metrics_history(self, filepath: str) -> None:
        """
        Save metrics history to file.
        
        Args:
            filepath: Path to save the metrics history
        """
        with open(filepath, 'w') as f:
            json.dump(self.metrics_history, f, indent=2, default=str)
        
        logging.info(f"Metrics history saved to {filepath}")
    
    def close(self) -> None:
        """Close all logging backends."""
        if self.tensorboard_writer:
            self.tensorboard_writer.close()
        
        if self.wandb_enabled and WANDB_AVAILABLE:
            try:
                wandb.finish()
            except Exception as e:
                logging.warning(f"Failed to close WandB: {e}")
        
        logging.info("Metrics logger closed")


def create_experiment_logger(experiment_name: str, config: Dict[str, Any]) -> MetricsLogger:
    """
    Create a metrics logger for a specific experiment.
    
    Args:
        experiment_name: Name of the experiment
        config: Logging configuration
        
    Returns:
        MetricsLogger instance
    """
    # Create experiment-specific log directory
    experiment_log_dir = f"{config.get('log_dir', 'logs')}/{experiment_name}"
    config['log_dir'] = experiment_log_dir
    
    return MetricsLogger(config)


def log_system_info() -> None:
    """Log system information for reproducibility."""
    import torch
    import psutil
    import platform
    
    system_info = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else "N/A",
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "cpu_count": psutil.cpu_count(),
        "memory_gb": psutil.virtual_memory().total / (1024**3)
    }
    
    logging.info("System Information:")
    for key, value in system_info.items():
        logging.info(f"  {key}: {value}")
    
    # Save system info to file
    with open("logs/system_info.json", 'w') as f:
        json.dump(system_info, f, indent=2, default=str)
