"""
Data Preprocessor for handling large-scale datasets (50GB+) efficiently.
Implements streaming processing, memory management, and domain-specific cleaning.
"""

import json
import logging
import re
import gc
from pathlib import Path
from typing import Dict, List, Optional, Iterator, Any
import pandas as pd
import numpy as np
from tqdm import tqdm
import psutil
from datasets import Dataset, DatasetDict
import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Efficient data preprocessor for large-scale LLM fine-tuning datasets.
    
    Features:
    - Streaming processing for 50GB+ datasets
    - Memory-efficient chunked processing
    - Domain-specific text cleaning
    - Quality control and validation
    - Parallel processing support
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the data preprocessor.
        
        Args:
            config: Configuration dictionary from data_config.yaml
        """
        self.config = config
        self.dataset_config = config.get("dataset", {})
        self.preprocessing_config = config.get("preprocessing", {})
        self.memory_config = config.get("memory", {})
        self.parallel_config = config.get("parallel", {})
        
        # Initialize processing stats
        self.stats = {
            "total_samples": 0,
            "processed_samples": 0,
            "filtered_samples": 0,
            "memory_usage": [],
            "processing_time": 0
        }
        
        logger.info(f"Initialized DataPreprocessor for {self.dataset_config.get('total_size_gb', 0)}GB dataset")
    
    def load_data_stream(self, file_path: str) -> Iterator[Dict[str, Any]]:
        """
        Load data in streaming fashion to handle large files.
        
        Args:
            file_path: Path to the data file
            
        Yields:
            Dictionary containing a single data sample
        """
        chunk_size = self.memory_config.get("chunk_size", 10000)
        
        if file_path.endswith('.jsonl'):
            with open(file_path, 'r', encoding='utf-8') as f:
                chunk = []
                for line_num, line in enumerate(f):
                    try:
                        sample = json.loads(line.strip())
                        chunk.append(sample)
                        
                        if len(chunk) >= chunk_size:
                            yield from chunk
                            chunk = []
                            
                            # Memory management
                            if line_num % (chunk_size * 10) == 0:
                                gc.collect()
                                
                    except json.JSONDecodeError as e:
                        logger.warning(f"Invalid JSON at line {line_num}: {e}")
                        continue
                
                # Yield remaining samples
                if chunk:
                    yield from chunk
                    
        elif file_path.endswith('.csv'):
            # Use pandas chunked reading for CSV files
            for chunk in pd.read_csv(file_path, chunksize=chunk_size):
                for _, row in chunk.iterrows():
                    yield row.to_dict()
                    
        elif file_path.endswith('.parquet'):
            # Use pyarrow for parquet files
            table = pq.read_table(file_path)
            for batch in table.to_batches(chunksize=chunk_size):
                for row in batch.to_pylist():
                    yield row
    
    def clean_text(self, text: str) -> str:
        """
        Apply text cleaning based on configuration.
        
        Args:
            text: Raw text to clean
            
        Returns:
            Cleaned text
        """
        if not isinstance(text, str):
            return ""
        
        text_cleaning = self.preprocessing_config.get("text_cleaning", {})
        
        if text_cleaning.get("remove_html", False):
            text = re.sub(r'<[^>]+>', '', text)
        
        if text_cleaning.get("remove_urls", False):
            text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        if text_cleaning.get("remove_emails", False):
            text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '', text)
        
        if text_cleaning.get("remove_phone_numbers", False):
            text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '', text)
        
        if text_cleaning.get("normalize_whitespace", False):
            text = re.sub(r'\s+', ' ', text).strip()
        
        if text_cleaning.get("lowercase", False):
            text = text.lower()
        
        return text
    
    def apply_domain_processing(self, text: str) -> str:
        """
        Apply domain-specific processing rules.
        
        Args:
            text: Text to process
            
        Returns:
            Processed text
        """
        domain_config = self.preprocessing_config.get("domain_processing", {})
        
        if domain_config.get("normalize_terminology", False):
            # Example: Standardize technical terms
            terminology_map = {
                r'\bML\b': 'Machine Learning',
                r'\bAI\b': 'Artificial Intelligence',
                r'\bAPI\b': 'Application Programming Interface',
                r'\bSaaS\b': 'Software as a Service',
            }
            
            for pattern, replacement in terminology_map.items():
                text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        
        return text
    
    def filter_sample(self, sample: Dict[str, Any]) -> bool:
        """
        Apply filtering criteria to determine if sample should be kept.
        
        Args:
            sample: Data sample to filter
            
        Returns:
            True if sample should be kept, False otherwise
        """
        filtering_config = self.preprocessing_config.get("filtering", {})
        quality_config = self.preprocessing_config.get("quality_control", {})
        
        # Extract text from sample
        text = sample.get("text", "")
        if isinstance(text, list):
            text = " ".join(text)
        
        # Length filtering
        min_length = filtering_config.get("min_length", 0)
        max_length = filtering_config.get("max_length", float('inf'))
        
        if len(text) < min_length or len(text) > max_length:
            return False
        
        # Quality control
        if quality_config.get("remove_empty", False) and not text.strip():
            return False
        
        if quality_config.get("remove_numeric_only", False):
            if re.match(r'^[\d\s\.,]+$', text):
                return False
        
        return True
    
    def process_chunk(self, chunk: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process a chunk of data samples.
        
        Args:
            chunk: List of data samples
            
        Returns:
            List of processed samples
        """
        processed_chunk = []
        
        for sample in chunk:
            try:
                # Extract text
                text = sample.get("text", "")
                if isinstance(text, list):
                    text = " ".join(text)
                
                # Apply filtering
                if not self.filter_sample({"text": text}):
                    self.stats["filtered_samples"] += 1
                    continue
                
                # Clean text
                cleaned_text = self.clean_text(text)
                
                # Apply domain processing
                processed_text = self.apply_domain_processing(cleaned_text)
                
                # Create processed sample
                processed_sample = {
                    "text": processed_text,
                    "original_length": len(text),
                    "processed_length": len(processed_text),
                    "sample_id": sample.get("id", f"sample_{self.stats['processed_samples']}")
                }
                
                processed_chunk.append(processed_sample)
                self.stats["processed_samples"] += 1
                
            except Exception as e:
                logger.error(f"Error processing sample: {e}")
                continue
        
        return processed_chunk
    
    def preprocess_dataset(self, input_path: str, output_path: str) -> Dict[str, Any]:
        """
        Preprocess the entire dataset with memory-efficient streaming.
        
        Args:
            input_path: Path to input data file
            output_path: Path to save processed data
            
        Returns:
            Processing statistics
        """
        logger.info(f"Starting preprocessing of {input_path}")
        
        # Create output directory
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        chunk_size = self.memory_config.get("chunk_size", 10000)
        processed_samples = []
        
        # Process data in streaming fashion
        with tqdm(desc="Processing dataset") as pbar:
            chunk = []
            
            for sample in self.load_data_stream(input_path):
                chunk.append(sample)
                self.stats["total_samples"] += 1
                
                if len(chunk) >= chunk_size:
                    # Process chunk
                    processed_chunk = self.process_chunk(chunk)
                    processed_samples.extend(processed_chunk)
                    
                    # Save chunk to disk to free memory
                    if len(processed_samples) >= chunk_size * 10:
                        self._save_chunk(processed_samples, output_path, append=True)
                        processed_samples = []
                    
                    chunk = []
                    pbar.update(len(processed_chunk))
                    
                    # Memory management
                    gc.collect()
                    self._log_memory_usage()
        
        # Process remaining samples
        if chunk:
            processed_chunk = self.process_chunk(chunk)
            processed_samples.extend(processed_chunk)
        
        # Save final samples
        if processed_samples:
            self._save_chunk(processed_samples, output_path, append=True)
        
        # Create final dataset
        self._create_final_dataset(output_path)
        
        logger.info(f"Preprocessing completed. Processed {self.stats['processed_samples']} samples")
        return self.stats
    
    def _save_chunk(self, samples: List[Dict[str, Any]], output_path: str, append: bool = False):
        """Save a chunk of processed samples to disk."""
        df = pd.DataFrame(samples)
        
        if append and Path(output_path).exists():
            df.to_parquet(output_path, engine='pyarrow', append=True)
        else:
            df.to_parquet(output_path, engine='pyarrow')
    
    def _create_final_dataset(self, output_path: str):
        """Create the final processed dataset."""
        # Read all chunks and create final dataset
        df = pd.read_parquet(output_path)
        
        # Split into train/val/test
        splitting_config = self.config.get("splitting", {})
        train_ratio = splitting_config.get("train_ratio", 0.8)
        val_ratio = splitting_config.get("val_ratio", 0.1)
        
        # Shuffle and split
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        train_size = int(len(df) * train_ratio)
        val_size = int(len(df) * val_ratio)
        
        train_df = df[:train_size]
        val_df = df[train_size:train_size + val_size]
        test_df = df[train_size + val_size:]
        
        # Save splits
        output_dir = Path(output_path).parent
        train_df.to_parquet(output_dir / "train.parquet")
        val_df.to_parquet(output_dir / "val.parquet")
        test_df.to_parquet(output_dir / "test.parquet")
        
        logger.info(f"Created dataset splits: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    
    def _log_memory_usage(self):
        """Log current memory usage."""
        memory_info = psutil.virtual_memory()
        self.stats["memory_usage"].append({
            "timestamp": pd.Timestamp.now(),
            "used_gb": memory_info.used / (1024**3),
            "available_gb": memory_info.available / (1024**3),
            "percent": memory_info.percent
        })
        
        if memory_info.percent > 90:
            logger.warning(f"High memory usage: {memory_info.percent}%")
    
    def get_processing_stats(self) -> Dict[str, Any]:
        """Get processing statistics."""
        return self.stats.copy()
