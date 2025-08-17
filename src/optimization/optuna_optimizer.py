"""
Optuna-based hyperparameter optimization for LLM fine-tuning.
Implements automated hyperparameter sweeps with advanced sampling and pruning strategies.
"""

import logging
import time
import json
from pathlib import Path
from typing import Dict, List, Optional, Any, Callable
import optuna
from optuna.samplers import TPESampler, RandomSampler, CmaEsSampler
from optuna.pruners import MedianPruner, PercentilePruner, HyperbandPruner
from optuna.visualization import plot_optimization_history, plot_param_importances
import yaml
import numpy as np
from tqdm import tqdm

from .objective_function import ObjectiveFunction
from ..training.trainer import LLMTrainer
from ..data.preprocessor import DataPreprocessor
from ..data.tokenizer import Tokenizer

logger = logging.getLogger(__name__)


class OptunaOptimizer:
    """
    Optuna-based hyperparameter optimizer for LLM fine-tuning.
    
    Features:
    - Automated hyperparameter sweeps
    - Advanced sampling strategies (TPE, CMA-ES, Random)
    - Intelligent pruning for early stopping
    - Multi-objective optimization support
    - Comprehensive visualization and analysis
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the Optuna optimizer.
        
        Args:
            config: Optimization configuration from optuna_config.yaml
        """
        self.config = config
        self.study_config = config.get("study", {})
        self.parameters_config = config.get("parameters", {})
        self.strategy_config = config.get("strategy", {})
        
        # Initialize study
        self.study = self._create_study()
        
        # Optimization state
        self.best_params = None
        self.best_value = None
        self.optimization_history = []
        
        logger.info(f"Optuna optimizer initialized: {self.study_config.get('name', 'unknown')}")
    
    def _create_study(self) -> optuna.Study:
        """Create Optuna study with specified configuration."""
        study_name = self.study_config.get("name", "llm_finetune_optimization")
        direction = self.study_config.get("direction", "minimize")
        storage = self.study_config.get("storage", "sqlite:///optuna_studies.db")
        
        # Create sampler
        sampler_name = self.study_config.get("sampler", "tpe")
        if sampler_name == "tpe":
            sampler = TPESampler(seed=42)
        elif sampler_name == "random":
            sampler = RandomSampler(seed=42)
        elif sampler_name == "cmaes":
            sampler = CmaEsSampler(seed=42)
        else:
            raise ValueError(f"Unsupported sampler: {sampler_name}")
        
        # Create pruner
        pruner_name = self.study_config.get("pruner", "median")
        if pruner_name == "median":
            pruner = MedianPruner(
                n_startup_trials=self.strategy_config.get("pruning", {}).get("n_startup_trials", 5),
                n_warmup_steps=self.strategy_config.get("pruning", {}).get("n_warmup_steps", 1000),
                interval_steps=self.strategy_config.get("pruning", {}).get("interval_steps", 1000)
            )
        elif pruner_name == "percentile":
            pruner = PercentilePruner(percentile=25.0)
        elif pruner_name == "hyperband":
            pruner = HyperbandPruner()
        else:
            pruner = None
        
        # Create study
        study = optuna.create_study(
            study_name=study_name,
            storage=storage,
            sampler=sampler,
            pruner=pruner,
            direction=direction,
            load_if_exists=True
        )
        
        return study
    
    def suggest_parameters(self, trial: optuna.Trial) -> Dict[str, Any]:
        """
        Suggest hyperparameters for a trial.
        
        Args:
            trial: Optuna trial object
            
        Returns:
            Dictionary of suggested hyperparameters
        """
        params = {}
        
        # Learning rate
        if "learning_rate" in self.parameters_config:
            lr_config = self.parameters_config["learning_rate"]
            if lr_config["type"] == "float":
                params["learning_rate"] = trial.suggest_float(
                    "learning_rate",
                    lr_config["low"],
                    lr_config["high"],
                    log=lr_config.get("log", True)
                )
        
        # Batch size
        if "batch_size" in self.parameters_config:
            batch_config = self.parameters_config["batch_size"]
            if batch_config["type"] == "categorical":
                params["batch_size"] = trial.suggest_categorical(
                    "batch_size",
                    batch_config["choices"]
                )
        
        # Gradient accumulation steps
        if "gradient_accumulation_steps" in self.parameters_config:
            gas_config = self.parameters_config["gradient_accumulation_steps"]
            if gas_config["type"] == "categorical":
                params["gradient_accumulation_steps"] = trial.suggest_categorical(
                    "gradient_accumulation_steps",
                    gas_config["choices"]
                )
        
        # Weight decay
        if "weight_decay" in self.parameters_config:
            wd_config = self.parameters_config["weight_decay"]
            if wd_config["type"] == "float":
                params["weight_decay"] = trial.suggest_float(
                    "weight_decay",
                    wd_config["low"],
                    wd_config["high"],
                    step=wd_config.get("step", 0.01)
                )
        
        # Warmup steps
        if "warmup_steps" in self.parameters_config:
            warmup_config = self.parameters_config["warmup_steps"]
            if warmup_config["type"] == "int":
                params["warmup_steps"] = trial.suggest_int(
                    "warmup_steps",
                    warmup_config["low"],
                    warmup_config["high"],
                    log=warmup_config.get("log", True),
                    step=warmup_config.get("step", 100)
                )
        
        # LoRA parameters
        if "lora_r" in self.parameters_config:
            lora_r_config = self.parameters_config["lora_r"]
            if lora_r_config["type"] == "categorical":
                params["lora_r"] = trial.suggest_categorical(
                    "lora_r",
                    lora_r_config["choices"]
                )
        
        if "lora_alpha" in self.parameters_config:
            lora_alpha_config = self.parameters_config["lora_alpha"]
            if lora_alpha_config["type"] == "categorical":
                params["lora_alpha"] = trial.suggest_categorical(
                    "lora_alpha",
                    lora_alpha_config["choices"]
                )
        
        if "lora_dropout" in self.parameters_config:
            lora_dropout_config = self.parameters_config["lora_dropout"]
            if lora_dropout_config["type"] == "float":
                params["lora_dropout"] = trial.suggest_float(
                    "lora_dropout",
                    lora_dropout_config["low"],
                    lora_dropout_config["high"],
                    step=lora_dropout_config.get("step", 0.05)
                )
        
        # Sequence length
        if "max_length" in self.parameters_config:
            max_len_config = self.parameters_config["max_length"]
            if max_len_config["type"] == "categorical":
                params["max_length"] = trial.suggest_categorical(
                    "max_length",
                    max_len_config["choices"]
                )
        
        # Scheduler type
        if "scheduler_type" in self.parameters_config:
            scheduler_config = self.parameters_config["scheduler_type"]
            if scheduler_config["type"] == "categorical":
                params["scheduler_type"] = trial.suggest_categorical(
                    "scheduler_type",
                    scheduler_config["choices"]
                )
        
        # Optimizer type
        if "optimizer_type" in self.parameters_config:
            optimizer_config = self.parameters_config["optimizer_type"]
            if optimizer_config["type"] == "categorical":
                params["optimizer_type"] = trial.suggest_categorical(
                    "optimizer_type",
                    optimizer_config["choices"]
                )
        
        # Mixed precision
        if "mixed_precision" in self.parameters_config:
            mp_config = self.parameters_config["mixed_precision"]
            if mp_config["type"] == "categorical":
                params["mixed_precision"] = trial.suggest_categorical(
                    "mixed_precision",
                    mp_config["choices"]
                )
        
        # Gradient checkpointing
        if "gradient_checkpointing" in self.parameters_config:
            gc_config = self.parameters_config["gradient_checkpointing"]
            if gc_config["type"] == "categorical":
                params["gradient_checkpointing"] = trial.suggest_categorical(
                    "gradient_checkpointing",
                    gc_config["choices"]
                )
        
        return params
    
    def objective_function(self, trial: optuna.Trial) -> float:
        """
        Objective function for hyperparameter optimization.
        
        Args:
            trial: Optuna trial object
            
        Returns:
            Objective value (e.g., validation loss)
        """
        # Suggest hyperparameters
        params = self.suggest_parameters(trial)
        
        try:
            # Update configuration with suggested parameters
            config = self._update_config_with_params(params)
            
            # Create objective function
            objective_func = ObjectiveFunction(config)
            
            # Run training and evaluation
            result = objective_func.run_trial(trial, params)
            
            # Log trial results
            self.optimization_history.append({
                "trial_number": trial.number,
                "params": params,
                "value": result,
                "duration": time.time() - trial.datetime_start.timestamp()
            })
            
            return result
            
        except Exception as e:
            logger.error(f"Trial {trial.number} failed: {e}")
            return float('inf')  # Return worst possible value
    
    def _update_config_with_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Update configuration with suggested hyperparameters."""
        # Deep copy the original config
        config = self._deep_copy_config()
        
        # Update training configuration
        if "learning_rate" in params:
            config["training"]["learning_rate"] = params["learning_rate"]
        
        if "batch_size" in params:
            config["training"]["batch_size"] = params["batch_size"]
        
        if "gradient_accumulation_steps" in params:
            config["training"]["gradient_accumulation_steps"] = params["gradient_accumulation_steps"]
        
        if "weight_decay" in params:
            config["training"]["weight_decay"] = params["weight_decay"]
        
        if "warmup_steps" in params:
            config["training"]["warmup_steps"] = params["warmup_steps"]
        
        if "max_length" in params:
            config["model"]["max_length"] = params["max_length"]
        
        if "scheduler_type" in params:
            config["scheduler"]["type"] = params["scheduler_type"]
        
        if "optimizer_type" in params:
            config["optimizer"]["type"] = params["optimizer_type"]
        
        if "mixed_precision" in params:
            config["hardware"]["mixed_precision"] = params["mixed_precision"]
        
        if "gradient_checkpointing" in params:
            config["training"]["gradient_checkpointing"] = params["gradient_checkpointing"]
        
        # Update PEFT configuration
        if "lora_r" in params:
            config["model"]["peft_config"]["r"] = params["lora_r"]
        
        if "lora_alpha" in params:
            config["model"]["peft_config"]["lora_alpha"] = params["lora_alpha"]
        
        if "lora_dropout" in params:
            config["model"]["peft_config"]["lora_dropout"] = params["lora_dropout"]
        
        return config
    
    def _deep_copy_config(self) -> Dict[str, Any]:
        """Create a deep copy of the configuration."""
        import copy
        return copy.deepcopy(self.config)
    
    def optimize(self, n_trials: Optional[int] = None, timeout: Optional[int] = None) -> Dict[str, Any]:
        """
        Run hyperparameter optimization.
        
        Args:
            n_trials: Number of trials to run
            timeout: Timeout in seconds
            
        Returns:
            Optimization results
        """
        n_trials = n_trials or self.strategy_config.get("n_trials", 100)
        timeout = timeout or self.strategy_config.get("timeout", 86400)
        
        logger.info(f"Starting optimization with {n_trials} trials, timeout: {timeout}s")
        
        # Run optimization
        self.study.optimize(
            self.objective_function,
            n_trials=n_trials,
            timeout=timeout,
            show_progress_bar=True
        )
        
        # Get best results
        self.best_params = self.study.best_params
        self.best_value = self.study.best_value
        
        # Generate results
        results = self._generate_optimization_results()
        
        logger.info(f"Optimization completed. Best value: {self.best_value:.4f}")
        logger.info(f"Best parameters: {self.best_params}")
        
        return results
    
    def _generate_optimization_results(self) -> Dict[str, Any]:
        """Generate comprehensive optimization results."""
        results = {
            "best_params": self.best_params,
            "best_value": self.best_value,
            "n_trials": len(self.study.trials),
            "optimization_history": self.optimization_history,
            "study_info": {
                "study_name": self.study.study_name,
                "direction": self.study.direction,
                "sampler": str(self.study.sampler),
                "pruner": str(self.study.pruner)
            }
        }
        
        # Add trial details
        results["trials"] = []
        for trial in self.study.trials:
            if trial.state == optuna.trial.TrialState.COMPLETE:
                results["trials"].append({
                    "number": trial.number,
                    "value": trial.value,
                    "params": trial.params,
                    "duration": (trial.datetime_complete - trial.datetime_start).total_seconds()
                })
        
        return results
    
    def save_results(self, output_path: str):
        """Save optimization results to file."""
        results = self._generate_optimization_results()
        
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save as JSON
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        # Save best parameters as YAML
        best_params_path = output_dir / "best_params.yaml"
        with open(best_params_path, 'w') as f:
            yaml.dump(self.best_params, f, default_flow_style=False)
        
        logger.info(f"Optimization results saved to {output_path}")
        logger.info(f"Best parameters saved to {best_params_path}")
    
    def create_visualizations(self, output_dir: str):
        """Create optimization visualizations."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Optimization history
        fig = plot_optimization_history(self.study)
        fig.write_html(output_path / "optimization_history.html")
        
        # Parameter importance
        fig = plot_param_importances(self.study)
        fig.write_html(output_path / "parameter_importance.html")
        
        logger.info(f"Visualizations saved to {output_dir}")
    
    def get_study_summary(self) -> Dict[str, Any]:
        """Get study summary statistics."""
        completed_trials = [t for t in self.study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        
        if not completed_trials:
            return {"error": "No completed trials"}
        
        values = [t.value for t in completed_trials]
        
        return {
            "n_trials": len(self.study.trials),
            "n_completed": len(completed_trials),
            "best_value": self.best_value,
            "mean_value": np.mean(values),
            "std_value": np.std(values),
            "min_value": np.min(values),
            "max_value": np.max(values)
        }
