#!/usr/bin/env python3
"""
Main training script for Custom LLM Fine-Tuning Pipeline.
Orchestrates data preprocessing, tokenization, training, and evaluation.
"""

import argparse
import logging
import os
import sys
import yaml
import json
from pathlib import Path
from typing import Dict, Any, Optional

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from data.preprocessor import DataPreprocessor
from data.tokenizer import Tokenizer
from training.trainer import LLMTrainer
from optimization.optuna_optimizer import OptunaOptimizer
from utils.logging_utils import setup_logging
from utils.config_utils import load_config, merge_configs


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="LLM Fine-Tuning Pipeline")
    
    # Configuration
    parser.add_argument("--config", type=str, default="config/training_config.yaml",
                       help="Path to training configuration file")
    parser.add_argument("--data_config", type=str, default="config/data_config.yaml",
                       help="Path to data configuration file")
    parser.add_argument("--optuna_config", type=str, default="config/optuna_config.yaml",
                       help="Path to Optuna configuration file")
    
    # Data paths
    parser.add_argument("--data_path", type=str, required=True,
                       help="Path to input dataset")
    parser.add_argument("--output_dir", type=str, default="outputs",
                       help="Output directory for models and results")
    parser.add_argument("--log_dir", type=str, default="logs",
                       help="Directory for logging")
    
    # Training parameters
    parser.add_argument("--num_epochs", type=int, default=3,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4,
                       help="Training batch size")
    parser.add_argument("--learning_rate", type=float, default=2e-5,
                       help="Learning rate")
    parser.add_argument("--model_name", type=str, default="openai/gpt2",
                       help="Base model name")
    
    # Optimization
    parser.add_argument("--run_optimization", action="store_true",
                       help="Run hyperparameter optimization")
    parser.add_argument("--n_trials", type=int, default=50,
                       help="Number of optimization trials")
    parser.add_argument("--optimization_timeout", type=int, default=3600,
                       help="Optimization timeout in seconds")
    
    # Mode
    parser.add_argument("--mode", type=str, default="full",
                       choices=["preprocess", "tokenize", "optimize", "train", "evaluate", "full"],
                       help="Pipeline mode to run")
    
    # Other
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--verbose", action="store_true",
                       help="Enable verbose logging")
    
    return parser.parse_args()


def setup_directories(output_dir: str, log_dir: str):
    """Create necessary directories."""
    directories = [
        output_dir,
        log_dir,
        f"{output_dir}/models",
        f"{output_dir}/checkpoints",
        f"{output_dir}/results",
        f"{output_dir}/cache",
        f"{log_dir}/tensorboard",
        f"{log_dir}/optuna"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    return directories


def preprocess_data(config: Dict[str, Any], data_path: str, output_dir: str) -> str:
    """Run data preprocessing."""
    logger.info("Starting data preprocessing...")
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor(config)
    
    # Define output path
    processed_path = f"{output_dir}/processed_data"
    
    # Preprocess dataset
    stats = preprocessor.preprocess_dataset(data_path, processed_path)
    
    logger.info(f"Data preprocessing completed. Stats: {stats}")
    return processed_path


def tokenize_data(config: Dict[str, Any], input_path: str, output_dir: str) -> str:
    """Run data tokenization."""
    logger.info("Starting data tokenization...")
    
    # Initialize tokenizer
    tokenizer = Tokenizer(config)
    
    # Define output path
    tokenized_path = f"{output_dir}/tokenized_data"
    
    # Tokenize dataset
    stats = tokenizer.tokenize_file(input_path, tokenized_path)
    
    logger.info(f"Data tokenization completed. Stats: {stats}")
    return tokenized_path


def run_hyperparameter_optimization(config: Dict[str, Any], data_path: str, 
                                  output_dir: str, n_trials: int, timeout: int) -> str:
    """Run hyperparameter optimization."""
    logger.info("Starting hyperparameter optimization...")
    
    # Initialize optimizer
    optimizer = OptunaOptimizer(config)
    
    # Run optimization
    results = optimizer.optimize(n_trials=n_trials, timeout=timeout)
    
    # Save results
    results_path = f"{output_dir}/optimization_results.json"
    optimizer.save_results(results_path)
    
    # Create visualizations
    viz_path = f"{output_dir}/visualizations"
    optimizer.create_visualizations(viz_path)
    
    # Save best parameters
    best_params_path = f"{output_dir}/best_params.yaml"
    with open(best_params_path, 'w') as f:
        yaml.dump(results["best_params"], f, default_flow_style=False)
    
    logger.info(f"Hyperparameter optimization completed. Best value: {results['best_value']:.4f}")
    return best_params_path


def train_model(config: Dict[str, Any], data_path: str, best_params_path: Optional[str],
               output_dir: str, num_epochs: int) -> str:
    """Run model training."""
    logger.info("Starting model training...")
    
    # Load best parameters if available
    if best_params_path and os.path.exists(best_params_path):
        with open(best_params_path, 'r') as f:
            best_params = yaml.safe_load(f)
        config = merge_configs(config, best_params)
        logger.info("Loaded optimized hyperparameters")
    
    # Initialize trainer
    trainer = LLMTrainer(config)
    
    # Load datasets
    from datasets import load_from_disk
    train_dataset = load_from_disk(f"{data_path}/train")
    val_dataset = load_from_disk(f"{data_path}/val")
    test_dataset = load_from_disk(f"{data_path}/test")
    
    # Train model
    trainer.train(train_dataset, val_dataset, test_dataset)
    
    # Save final model
    model_path = f"{output_dir}/models/final_model"
    trainer.save_checkpoint("final_model")
    
    # Get training stats
    training_stats = trainer.get_training_stats()
    stats_path = f"{output_dir}/training_stats.json"
    with open(stats_path, 'w') as f:
        json.dump(training_stats, f, indent=2, default=str)
    
    logger.info("Model training completed")
    return model_path


def evaluate_model(model_path: str, data_path: str, output_dir: str):
    """Run model evaluation."""
    logger.info("Starting model evaluation...")
    
    # Load model and tokenizer
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_from_disk
    import torch
    
    model = AutoModelForCausalLM.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    # Load test dataset
    test_dataset = load_from_disk(f"{data_path}/test")
    
    # Run evaluation
    model.eval()
    total_loss = 0
    num_batches = 0
    
    with torch.no_grad():
        for batch in test_dataset:
            inputs = tokenizer(batch["text"], return_tensors="pt", truncation=True, max_length=512)
            outputs = model(**inputs, labels=inputs["input_ids"])
            total_loss += outputs.loss.item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches
    perplexity = torch.exp(torch.tensor(avg_loss)).item()
    
    # Save evaluation results
    eval_results = {
        "test_loss": avg_loss,
        "test_perplexity": perplexity,
        "model_path": model_path
    }
    
    eval_path = f"{output_dir}/evaluation_results.json"
    with open(eval_path, 'w') as f:
        json.dump(eval_results, f, indent=2)
    
    logger.info(f"Model evaluation completed. Test Loss: {avg_loss:.4f}, Perplexity: {perplexity:.4f}")


def main():
    """Main function."""
    args = parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    setup_logging({"log_level": log_level, "log_dir": args.log_dir})
    
    # Set random seed
    import torch
    import numpy as np
    import random
    
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    
    # Setup directories
    directories = setup_directories(args.output_dir, args.log_dir)
    
    # Load configurations
    training_config = load_config(args.config)
    data_config = load_config(args.data_config)
    optuna_config = load_config(args.optuna_config)
    
    # Merge configurations
    config = {
        "training": training_config,
        "data": data_config,
        "optimization": optuna_config
    }
    
    # Update config with command line arguments
    config["training"]["num_epochs"] = args.num_epochs
    config["training"]["batch_size"] = args.batch_size
    config["training"]["learning_rate"] = args.learning_rate
    config["model"]["base_model"] = args.model_name
    
    logger.info(f"Starting LLM Fine-Tuning Pipeline in {args.mode} mode")
    
    try:
        if args.mode in ["preprocess", "full"]:
            processed_path = preprocess_data(data_config, args.data_path, args.output_dir)
        
        if args.mode in ["tokenize", "full"]:
            input_path = processed_path if args.mode == "full" else args.data_path
            tokenized_path = tokenize_data(data_config, input_path, args.output_dir)
        
        if args.mode in ["optimize", "full"] and args.run_optimization:
            data_path = tokenized_path if args.mode == "full" else args.data_path
            best_params_path = run_hyperparameter_optimization(
                optuna_config, data_path, args.output_dir, args.n_trials, args.optimization_timeout
            )
        else:
            best_params_path = None
        
        if args.mode in ["train", "full"]:
            data_path = tokenized_path if args.mode == "full" else args.data_path
            model_path = train_model(
                training_config, data_path, best_params_path, args.output_dir, args.num_epochs
            )
        
        if args.mode in ["evaluate", "full"]:
            data_path = tokenized_path if args.mode == "full" else args.data_path
            model_path = model_path if args.mode == "full" else f"{args.output_dir}/models/final_model"
            evaluate_model(model_path, data_path, args.output_dir)
        
        logger.info("LLM Fine-Tuning Pipeline completed successfully!")
        
        # Print summary
        print("\n" + "="*50)
        print("PIPELINE SUMMARY")
        print("="*50)
        print(f"Output Directory: {args.output_dir}")
        print(f"Log Directory: {args.log_dir}")
        if args.mode == "full":
            print(f"Processed Data: {processed_path}")
            print(f"Tokenized Data: {tokenized_path}")
            if best_params_path:
                print(f"Best Parameters: {best_params_path}")
            print(f"Final Model: {model_path}")
        print("="*50)
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise


if __name__ == "__main__":
    main()
