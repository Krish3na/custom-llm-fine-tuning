#!/usr/bin/env python3
"""
Comprehensive script to run the entire Custom LLM Fine-Tuning Pipeline.
This script orchestrates data preprocessing, hyperparameter optimization, training, and evaluation.
"""

import argparse
import logging
import os
import sys
import time
import yaml
import json
from pathlib import Path
from typing import Dict, Any, Optional
import subprocess

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from utils.logging_utils import setup_logging, log_system_info, MetricsLogger
from utils.config_utils import load_config


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Custom LLM Fine-Tuning Pipeline")
    
    # Pipeline configuration
    parser.add_argument("--config_dir", type=str, default="src/config",
                       help="Directory containing configuration files")
    parser.add_argument("--data_path", type=str, required=True,
                       help="Path to the 50GB domain-specific dataset")
    parser.add_argument("--output_dir", type=str, default="outputs",
                       help="Output directory for all results")
    parser.add_argument("--experiment_name", type=str, default="llm_finetune_experiment",
                       help="Name of the experiment")
    
    # Pipeline stages
    parser.add_argument("--skip_preprocessing", action="store_true",
                       help="Skip data preprocessing stage")
    parser.add_argument("--skip_optimization", action="store_true",
                       help="Skip hyperparameter optimization")
    parser.add_argument("--skip_training", action="store_true",
                       help="Skip model training")
    parser.add_argument("--skip_evaluation", action="store_true",
                       help="Skip model evaluation")
    
    # Training parameters
    parser.add_argument("--model_name", type=str, default="openai/gpt2",
                       help="Base model to fine-tune")
    parser.add_argument("--num_epochs", type=int, default=3,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4,
                       help="Training batch size")
    parser.add_argument("--learning_rate", type=float, default=2e-5,
                       help="Learning rate")
    
    # Optimization parameters
    parser.add_argument("--n_trials", type=int, default=50,
                       help="Number of optimization trials")
    parser.add_argument("--optimization_timeout", type=int, default=3600,
                       help="Optimization timeout in seconds")
    
    # Resource configuration
    parser.add_argument("--gpu_memory_limit", type=int, default=24,
                       help="GPU memory limit in GB")
    parser.add_argument("--num_workers", type=int, default=8,
                       help="Number of data loading workers")
    
    # Monitoring
    parser.add_argument("--enable_tensorboard", action="store_true", default=True,
                       help="Enable TensorBoard logging")
    parser.add_argument("--enable_wandb", action="store_true",
                       help="Enable WandB logging")
    parser.add_argument("--tensorboard_port", type=int, default=6006,
                       help="TensorBoard port")
    
    # Other
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--verbose", action="store_true",
                       help="Enable verbose logging")
    parser.add_argument("--dry_run", action="store_true",
                       help="Dry run - show what would be executed")
    
    return parser.parse_args()


def setup_environment(args):
    """Setup the environment for the pipeline."""
    # Create output directories
    directories = [
        args.output_dir,
        f"{args.output_dir}/models",
        f"{args.output_dir}/checkpoints",
        f"{args.output_dir}/results",
        f"{args.output_dir}/logs",
        f"{args.output_dir}/cache",
        f"{args.output_dir}/logs/tensorboard",
        f"{args.output_dir}/logs/optuna"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    logging_config = {
        "log_level": "DEBUG" if args.verbose else "INFO",
        "log_dir": f"{args.output_dir}/logs",
        "tensorboard": args.enable_tensorboard,
        "wandb": args.enable_wandb
    }
    
    setup_logging(logging_config)
    
    # Log system information
    log_system_info()
    
    logging.info(f"Pipeline environment setup completed")
    logging.info(f"Output directory: {args.output_dir}")
    logging.info(f"Experiment name: {args.experiment_name}")


def load_configurations(args) -> Dict[str, Any]:
    """Load all configuration files."""
    config_dir = Path(args.config_dir)
    
    configs = {}
    config_files = {
        "training": "training_config.yaml",
        "data": "data_config.yaml",
        "optuna": "optuna_config.yaml"
    }
    
    for config_name, filename in config_files.items():
        config_path = config_dir / filename
        if config_path.exists():
            configs[config_name] = load_config(str(config_path))
            logging.info(f"Loaded {config_name} configuration from {config_path}")
        else:
            logging.warning(f"Configuration file not found: {config_path}")
            configs[config_name] = {}
    
    return configs


def update_configs_with_args(configs: Dict[str, Any], args) -> Dict[str, Any]:
    """Update configurations with command line arguments."""
    # Update training config
    if "training" in configs:
        configs["training"]["num_epochs"] = args.num_epochs
        configs["training"]["batch_size"] = args.batch_size
        configs["training"]["learning_rate"] = args.learning_rate
    
    # Update model config
    if "model" not in configs:
        configs["model"] = {}
    configs["model"]["base_model"] = args.model_name
    
    # Update data config
    if "data" in configs:
        configs["data"]["dataset"]["total_size_gb"] = 50  # 50GB dataset
        configs["data"]["parallel"]["num_workers"] = args.num_workers
    
    # Update optimization config
    if "optuna" in configs:
        configs["optuna"]["strategy"]["n_trials"] = args.n_trials
        configs["optuna"]["strategy"]["timeout"] = args.optimization_timeout
    
    return configs


def run_data_preprocessing(args, configs: Dict[str, Any]) -> str:
    """Run data preprocessing stage."""
    if args.skip_preprocessing:
        logging.info("Skipping data preprocessing")
        return args.data_path
    
    logging.info("Starting data preprocessing stage...")
    start_time = time.time()
    
    # Prepare command
    cmd = [
        "python", "src/training/train.py",
        "--mode", "preprocess",
        "--data_path", args.data_path,
        "--output_dir", args.output_dir,
        "--data_config", f"{args.config_dir}/data_config.yaml",
        "--verbose" if args.verbose else ""
    ]
    cmd = [arg for arg in cmd if arg]  # Remove empty strings
    
    if args.dry_run:
        logging.info(f"DRY RUN - Would execute: {' '.join(cmd)}")
        return f"{args.output_dir}/processed_data"
    
    # Execute preprocessing
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        logging.info("Data preprocessing completed successfully")
        logging.debug(f"Preprocessing output: {result.stdout}")
    except subprocess.CalledProcessError as e:
        logging.error(f"Data preprocessing failed: {e}")
        logging.error(f"Error output: {e.stderr}")
        raise
    
    preprocessing_time = time.time() - start_time
    logging.info(f"Data preprocessing completed in {preprocessing_time:.2f} seconds")
    
    return f"{args.output_dir}/processed_data"


def run_tokenization(args, configs: Dict[str, Any], input_path: str) -> str:
    """Run data tokenization stage."""
    logging.info("Starting data tokenization stage...")
    start_time = time.time()
    
    # Prepare command
    cmd = [
        "python", "src/training/train.py",
        "--mode", "tokenize",
        "--data_path", input_path,
        "--output_dir", args.output_dir,
        "--data_config", f"{args.config_dir}/data_config.yaml",
        "--verbose" if args.verbose else ""
    ]
    cmd = [arg for arg in cmd if arg]  # Remove empty strings
    
    if args.dry_run:
        logging.info(f"DRY RUN - Would execute: {' '.join(cmd)}")
        return f"{args.output_dir}/tokenized_data"
    
    # Execute tokenization
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        logging.info("Data tokenization completed successfully")
        logging.debug(f"Tokenization output: {result.stdout}")
    except subprocess.CalledProcessError as e:
        logging.error(f"Data tokenization failed: {e}")
        logging.error(f"Error output: {e.stderr}")
        raise
    
    tokenization_time = time.time() - start_time
    logging.info(f"Data tokenization completed in {tokenization_time:.2f} seconds")
    
    return f"{args.output_dir}/tokenized_data"


def run_hyperparameter_optimization(args, configs: Dict[str, Any], data_path: str) -> Optional[str]:
    """Run hyperparameter optimization stage."""
    if args.skip_optimization:
        logging.info("Skipping hyperparameter optimization")
        return None
    
    logging.info("Starting hyperparameter optimization stage...")
    start_time = time.time()
    
    # Prepare command
    cmd = [
        "python", "src/training/train.py",
        "--mode", "optimize",
        "--data_path", data_path,
        "--output_dir", args.output_dir,
        "--optuna_config", f"{args.config_dir}/optuna_config.yaml",
        "--n_trials", str(args.n_trials),
        "--optimization_timeout", str(args.optimization_timeout),
        "--run_optimization",
        "--verbose" if args.verbose else ""
    ]
    cmd = [arg for arg in cmd if arg]  # Remove empty strings
    
    if args.dry_run:
        logging.info(f"DRY RUN - Would execute: {' '.join(cmd)}")
        return f"{args.output_dir}/best_params.yaml"
    
    # Execute optimization
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        logging.info("Hyperparameter optimization completed successfully")
        logging.debug(f"Optimization output: {result.stdout}")
    except subprocess.CalledProcessError as e:
        logging.error(f"Hyperparameter optimization failed: {e}")
        logging.error(f"Error output: {e.stderr}")
        raise
    
    optimization_time = time.time() - start_time
    logging.info(f"Hyperparameter optimization completed in {optimization_time:.2f} seconds")
    
    return f"{args.output_dir}/best_params.yaml"


def run_model_training(args, configs: Dict[str, Any], data_path: str, best_params_path: Optional[str]) -> str:
    """Run model training stage."""
    if args.skip_training:
        logging.info("Skipping model training")
        return f"{args.output_dir}/models/final_model"
    
    logging.info("Starting model training stage...")
    start_time = time.time()
    
    # Prepare command
    cmd = [
        "python", "src/training/train.py",
        "--mode", "train",
        "--data_path", data_path,
        "--output_dir", args.output_dir,
        "--config", f"{args.config_dir}/training_config.yaml",
        "--num_epochs", str(args.num_epochs),
        "--batch_size", str(args.batch_size),
        "--learning_rate", str(args.learning_rate),
        "--model_name", args.model_name,
        "--verbose" if args.verbose else ""
    ]
    
    if best_params_path:
        cmd.extend(["--best_params", best_params_path])
    
    cmd = [arg for arg in cmd if arg]  # Remove empty strings
    
    if args.dry_run:
        logging.info(f"DRY RUN - Would execute: {' '.join(cmd)}")
        return f"{args.output_dir}/models/final_model"
    
    # Execute training
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        logging.info("Model training completed successfully")
        logging.debug(f"Training output: {result.stdout}")
    except subprocess.CalledProcessError as e:
        logging.error(f"Model training failed: {e}")
        logging.error(f"Error output: {e.stderr}")
        raise
    
    training_time = time.time() - start_time
    logging.info(f"Model training completed in {training_time:.2f} seconds")
    
    return f"{args.output_dir}/models/final_model"


def run_model_evaluation(args, configs: Dict[str, Any], model_path: str, data_path: str):
    """Run model evaluation stage."""
    if args.skip_evaluation:
        logging.info("Skipping model evaluation")
        return
    
    logging.info("Starting model evaluation stage...")
    start_time = time.time()
    
    # Prepare command
    cmd = [
        "python", "src/training/train.py",
        "--mode", "evaluate",
        "--data_path", data_path,
        "--output_dir", args.output_dir,
        "--model_path", model_path,
        "--verbose" if args.verbose else ""
    ]
    cmd = [arg for arg in cmd if arg]  # Remove empty strings
    
    if args.dry_run:
        logging.info(f"DRY RUN - Would execute: {' '.join(cmd)}")
        return
    
    # Execute evaluation
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        logging.info("Model evaluation completed successfully")
        logging.debug(f"Evaluation output: {result.stdout}")
    except subprocess.CalledProcessError as e:
        logging.error(f"Model evaluation failed: {e}")
        logging.error(f"Error output: {e.stderr}")
        raise
    
    evaluation_time = time.time() - start_time
    logging.info(f"Model evaluation completed in {evaluation_time:.2f} seconds")


def start_tensorboard(args):
    """Start TensorBoard for monitoring."""
    if not args.enable_tensorboard:
        return None
    
    logging.info(f"Starting TensorBoard on port {args.tensorboard_port}")
    
    cmd = [
        "tensorboard",
        "--logdir", f"{args.output_dir}/logs/tensorboard",
        "--port", str(args.tensorboard_port),
        "--host", "0.0.0.0"
    ]
    
    if args.dry_run:
        logging.info(f"DRY RUN - Would execute: {' '.join(cmd)}")
        return None
    
    try:
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        logging.info(f"TensorBoard started with PID: {process.pid}")
        return process
    except Exception as e:
        logging.error(f"Failed to start TensorBoard: {e}")
        return None


def generate_pipeline_report(args, configs: Dict[str, Any], stage_results: Dict[str, Any]):
    """Generate a comprehensive pipeline report."""
    report = {
        "experiment_name": args.experiment_name,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pipeline_configuration": {
            "model_name": args.model_name,
            "num_epochs": args.num_epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "n_trials": args.n_trials,
            "optimization_timeout": args.optimization_timeout
        },
        "stages_completed": {
            "preprocessing": not args.skip_preprocessing,
            "tokenization": True,
            "optimization": not args.skip_optimization,
            "training": not args.skip_training,
            "evaluation": not args.skip_evaluation
        },
        "stage_results": stage_results,
        "outputs": {
            "output_dir": args.output_dir,
            "models_dir": f"{args.output_dir}/models",
            "checkpoints_dir": f"{args.output_dir}/checkpoints",
            "results_dir": f"{args.output_dir}/results",
            "logs_dir": f"{args.output_dir}/logs"
        }
    }
    
    # Save report
    report_path = f"{args.output_dir}/pipeline_report.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    logging.info(f"Pipeline report saved to {report_path}")
    
    # Print summary
    print("\n" + "="*60)
    print("CUSTOM LLM FINE-TUNING PIPELINE - COMPLETED")
    print("="*60)
    print(f"Experiment: {args.experiment_name}")
    print(f"Model: {args.model_name}")
    print(f"Output Directory: {args.output_dir}")
    print(f"Stages Completed: {sum(report['stages_completed'].values())}/5")
    print("\nStage Results:")
    for stage, completed in report['stages_completed'].items():
        status = "✓" if completed else "✗"
        print(f"  {stage.capitalize()}: {status}")
    print("="*60)


def main():
    """Main function to run the entire pipeline."""
    args = parse_args()
    
    # Setup environment
    setup_environment(args)
    
    # Load configurations
    configs = load_configurations(args)
    configs = update_configs_with_args(configs, args)
    
    # Start TensorBoard
    tensorboard_process = start_tensorboard(args)
    
    # Track stage results
    stage_results = {}
    
    try:
        # Stage 1: Data Preprocessing
        processed_path = run_data_preprocessing(args, configs)
        stage_results["preprocessing"] = {"output_path": processed_path}
        
        # Stage 2: Tokenization
        tokenized_path = run_tokenization(args, configs, processed_path)
        stage_results["tokenization"] = {"output_path": tokenized_path}
        
        # Stage 3: Hyperparameter Optimization
        best_params_path = run_hyperparameter_optimization(args, configs, tokenized_path)
        stage_results["optimization"] = {"best_params_path": best_params_path}
        
        # Stage 4: Model Training
        model_path = run_model_training(args, configs, tokenized_path, best_params_path)
        stage_results["training"] = {"model_path": model_path}
        
        # Stage 5: Model Evaluation
        run_model_evaluation(args, configs, model_path, tokenized_path)
        stage_results["evaluation"] = {"completed": True}
        
        # Generate final report
        generate_pipeline_report(args, configs, stage_results)
        
        logging.info("🎉 Custom LLM Fine-Tuning Pipeline completed successfully!")
        
    except Exception as e:
        logging.error(f"❌ Pipeline failed: {e}")
        raise
    
    finally:
        # Cleanup
        if tensorboard_process:
            logging.info("Stopping TensorBoard...")
            tensorboard_process.terminate()
            tensorboard_process.wait()


if __name__ == "__main__":
    main()
