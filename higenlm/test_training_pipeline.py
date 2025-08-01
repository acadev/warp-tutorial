#!/usr/bin/env python3
"""Test script for the integrated training pipeline"""

import sys
import logging
from pathlib import Path
from dataclasses import dataclass

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from train_integrated_model import IntegratedModelTrainer

@dataclass
class TestConfig:
    # Data configuration
    email: str = "test@example.com"
    data_dir: str = "test_data"
    num_genomes: int = 5  # Use fewer genomes for testing
    
    # Model configuration
    hidden_size: int = 256
    num_layers: int = 2
    num_heads: int = 4
    intermediate_size: int = 512
    max_genomic_length: int = 10000  # Shorter for testing
    
    bacformer_hidden_size: int = 256
    bacformer_num_layers: int = 2
    bacformer_num_heads: int = 4
    max_proteins: int = 100  # Fewer proteins for testing
    
    output_dim: int = 256
    
    # Training configuration  
    batch_size: int = 2
    num_epochs: int = 2  # Very short training for testing
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    num_workers: int = 2
    
    # Logging and saving
    output_dir: str = "test_outputs"
    log_interval: int = 5
    save_interval: int = 1

def main():
    logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(name)s:%(message)s')
    
    config = TestConfig()
    trainer = IntegratedModelTrainer(config)
    
    try:
        # Prepare dataset
        trainer.prepare_dataset()
        
        # Initialize model
        trainer.initialize_model()
        
        # Run training
        trainer.train()
        
        print("\n✅ Training pipeline test completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Training pipeline test failed: {e}")
        raise

if __name__ == "__main__":
    main()
