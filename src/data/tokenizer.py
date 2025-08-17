"""
Tokenizer module for efficient tokenization of large-scale datasets.
Implements caching, memory management, and dynamic padding strategies.
"""

import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Union, Any
import torch
from transformers import AutoTokenizer, PreTrainedTokenizer
from datasets import Dataset
import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)


class Tokenizer:
    """
    Efficient tokenizer for large-scale LLM fine-tuning datasets.
    
    Features:
    - Caching for repeated tokenization
    - Memory-efficient processing
    - Dynamic padding and truncation
    - Batch processing optimization
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the tokenizer.
        
        Args:
            config: Tokenization configuration from data_config.yaml
        """
        self.config = config
        self.tokenization_config = config.get("tokenization", {})
        self.caching_config = config.get("caching", {})
        
        # Initialize tokenizer
        self.tokenizer = self._load_tokenizer()
        
        # Initialize cache
        self.cache = {}
        self.cache_enabled = self.caching_config.get("enabled", True)
        
        logger.info(f"Initialized tokenizer: {self.tokenization_config.get('tokenizer_name', 'unknown')}")
    
    def _load_tokenizer(self) -> PreTrainedTokenizer:
        """Load the tokenizer from HuggingFace."""
        tokenizer_name = self.tokenization_config.get("tokenizer_name", "openai/gpt2")
        
        try:
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
            
            # Set special tokens
            special_tokens = self.tokenization_config.get("special_tokens", {})
            for token_type, token_value in special_tokens.items():
                if hasattr(tokenizer, f"{token_type}_token"):
                    setattr(tokenizer, f"{token_type}_token", token_value)
            
            # Set padding token if not set
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            
            return tokenizer
            
        except Exception as e:
            logger.error(f"Failed to load tokenizer {tokenizer_name}: {e}")
            raise
    
    def tokenize_text(self, text: str, max_length: Optional[int] = None) -> Dict[str, torch.Tensor]:
        """
        Tokenize a single text sample.
        
        Args:
            text: Text to tokenize
            max_length: Maximum sequence length
            
        Returns:
            Dictionary containing tokenized tensors
        """
        if not isinstance(text, str):
            text = str(text)
        
        # Check cache
        if self.cache_enabled and text in self.cache:
            return self.cache[text]
        
        max_length = max_length or self.tokenization_config.get("max_length", 512)
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=max_length,
            truncation=self.tokenization_config.get("truncation", True),
            padding=self.tokenization_config.get("padding", "max_length"),
            return_tensors=self.tokenization_config.get("return_tensors", "pt")
        )
        
        # Cache result
        if self.cache_enabled:
            self.cache[text] = encoding
        
        return encoding
    
    def tokenize_batch(self, texts: List[str], max_length: Optional[int] = None) -> Dict[str, torch.Tensor]:
        """
        Tokenize a batch of texts efficiently.
        
        Args:
            texts: List of texts to tokenize
            max_length: Maximum sequence length
            
        Returns:
            Dictionary containing batched tokenized tensors
        """
        max_length = max_length or self.tokenization_config.get("max_length", 512)
        
        # Use dynamic padding if enabled
        padding_strategy = "max_length"
        if self.tokenization_config.get("dynamic_padding", False):
            padding_strategy = "longest"
        
        # Tokenize batch
        encoding = self.tokenizer(
            texts,
            max_length=max_length,
            truncation=self.tokenization_config.get("truncation", True),
            padding=padding_strategy,
            return_tensors=self.tokenization_config.get("return_tensors", "pt")
        )
        
        return encoding
    
    def tokenize_dataset(self, dataset: Dataset, text_column: str = "text", 
                        batch_size: int = 1000) -> Dataset:
        """
        Tokenize an entire dataset efficiently.
        
        Args:
            dataset: HuggingFace dataset to tokenize
            text_column: Name of the text column
            batch_size: Batch size for processing
            
        Returns:
            Tokenized dataset
        """
        logger.info(f"Tokenizing dataset with {len(dataset)} samples")
        
        def tokenize_function(examples):
            texts = examples[text_column]
            if isinstance(texts, str):
                texts = [texts]
            
            # Tokenize batch
            tokenized = self.tokenize_batch(texts)
            
            return {
                "input_ids": tokenized["input_ids"],
                "attention_mask": tokenized["attention_mask"],
                "labels": tokenized["input_ids"].clone()  # For causal LM
            }
        
        # Apply tokenization
        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            batch_size=batch_size,
            remove_columns=dataset.column_names,
            desc="Tokenizing dataset"
        )
        
        logger.info(f"Tokenization completed. Dataset shape: {tokenized_dataset.shape}")
        return tokenized_dataset
    
    def tokenize_file(self, input_path: str, output_path: str, 
                     text_column: str = "text", batch_size: int = 1000) -> Dict[str, Any]:
        """
        Tokenize a file and save the tokenized data.
        
        Args:
            input_path: Path to input file
            output_path: Path to save tokenized data
            text_column: Name of the text column
            batch_size: Batch size for processing
            
        Returns:
            Tokenization statistics
        """
        logger.info(f"Tokenizing file: {input_path}")
        
        # Load dataset
        if input_path.endswith('.parquet'):
            dataset = Dataset.from_parquet(input_path)
        elif input_path.endswith('.csv'):
            dataset = Dataset.from_csv(input_path)
        elif input_path.endswith('.json'):
            dataset = Dataset.from_json(input_path)
        else:
            raise ValueError(f"Unsupported file format: {input_path}")
        
        # Tokenize dataset
        tokenized_dataset = self.tokenize_dataset(dataset, text_column, batch_size)
        
        # Save tokenized dataset
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        tokenized_dataset.save_to_disk(output_path)
        
        # Calculate statistics
        stats = {
            "total_samples": len(dataset),
            "tokenized_samples": len(tokenized_dataset),
            "vocab_size": self.tokenizer.vocab_size,
            "max_length": self.tokenization_config.get("max_length", 512),
            "average_tokens": self._calculate_average_tokens(tokenized_dataset)
        }
        
        logger.info(f"Tokenization completed. Stats: {stats}")
        return stats
    
    def _calculate_average_tokens(self, dataset: Dataset) -> float:
        """Calculate average number of tokens per sample."""
        total_tokens = 0
        total_samples = len(dataset)
        
        for i in range(0, total_samples, 1000):
            batch = dataset[i:i+1000]
            if "input_ids" in batch:
                batch_tokens = sum(len(ids) for ids in batch["input_ids"])
                total_tokens += batch_tokens
        
        return total_tokens / total_samples if total_samples > 0 else 0
    
    def save_cache(self, cache_path: str):
        """Save tokenization cache to disk."""
        if not self.cache_enabled:
            return
        
        cache_dir = Path(cache_path).parent
        cache_dir.mkdir(parents=True, exist_ok=True)
        
        with open(cache_path, 'wb') as f:
            pickle.dump(self.cache, f)
        
        logger.info(f"Saved tokenization cache to {cache_path}")
    
    def load_cache(self, cache_path: str):
        """Load tokenization cache from disk."""
        if not self.cache_enabled:
            return
        
        if Path(cache_path).exists():
            with open(cache_path, 'rb') as f:
                self.cache = pickle.load(f)
            logger.info(f"Loaded tokenization cache from {cache_path}")
    
    def clear_cache(self):
        """Clear the tokenization cache."""
        self.cache.clear()
        logger.info("Cleared tokenization cache")
    
    def get_vocab_size(self) -> int:
        """Get the vocabulary size."""
        return self.tokenizer.vocab_size
    
    def get_special_tokens(self) -> Dict[str, str]:
        """Get special tokens."""
        return {
            "bos_token": self.tokenizer.bos_token,
            "eos_token": self.tokenizer.eos_token,
            "pad_token": self.tokenizer.pad_token,
            "unk_token": self.tokenizer.unk_token
        }
    
    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs."""
        return self.tokenizer.encode(text)
    
    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs to text."""
        return self.tokenizer.decode(token_ids)
    
    def get_tokenizer_info(self) -> Dict[str, Any]:
        """Get tokenizer information."""
        return {
            "name": self.tokenization_config.get("tokenizer_name", "unknown"),
            "vocab_size": self.tokenizer.vocab_size,
            "model_max_length": self.tokenizer.model_max_length,
            "special_tokens": self.get_special_tokens(),
            "config": self.tokenization_config
        }
