#!/usr/bin/env python3
"""
Convenience script for running HiGenLM-Bacformer training with wandb logging.

This script provides easy-to-use presets for different training scenarios.
"""

import subprocess
import argparse
import sys
from pathlib import Path

def run_training(config_name, email, **kwargs):
    """Run training with predefined configurations"""
    
    # Base command
    cmd = [
        "python", "train_integrated_model.py",
        "--email", email,
        "--use-wandb"
    ]
    
    # Configuration presets
    configs = {
        "test": {
            "wandb_project": "higenlm-test",
            "wandb_run_name": "quick-test",
            "num_genomes": 5,
            "num_epochs": 3,
            "batch_size": 2,
            "hidden_size": 256,
            "max_genomic_length": 10000,
            "data_dir": "test_data",
            "output_dir": "test_outputs"
        },
        "small": {
            "wandb_project": "higenlm-small",
            "num_genomes": 10,
            "num_epochs": 10,
            "batch_size": 4,
            "hidden_size": 256,
            "max_genomic_length": 25000,
            "data_dir": "small_data",
            "output_dir": "small_outputs"
        },
        "medium": {
            "wandb_project": "higenlm-medium",
            "num_genomes": 50,
            "num_epochs": 20,
            "batch_size": 8,
            "hidden_size": 512,
            "max_genomic_length": 50000,
            "data_dir": "medium_data",
            "output_dir": "medium_outputs"
        },
        "large": {
            "wandb_project": "higenlm-large",
            "num_genomes": 100,
            "num_epochs": 50,
            "batch_size": 16,
            "hidden_size": 768,
            "max_genomic_length": 100000,
            "data_dir": "large_data",
            "output_dir": "large_outputs"
        }
    }
    
    if config_name not in configs:
        print(f"❌ Unknown config: {config_name}")
        print(f"Available configs: {list(configs.keys())}")
        return 1
    
    # Get configuration
    config = configs[config_name]
    
    # Override with any provided kwargs
    config.update(kwargs)
    
    # Add arguments to command
    for key, value in config.items():
        if key.startswith("wandb_"):
            cmd.extend([f"--{key.replace('_', '-')}", str(value)])
        else:
            cmd.extend([f"--{key.replace('_', '-')}", str(value)])
    
    print(f"🚀 Running training with config: {config_name}")
    print(f"📊 Wandb project: {config['wandb_project']}")
    print(f"🧬 Number of genomes: {config['num_genomes']}")
    print(f"📈 Number of epochs: {config['num_epochs']}")
    print(f"💾 Batch size: {config['batch_size']}")
    print()
    print("Command:", " ".join(cmd))
    print()
    
    # Run the training
    try:
        result = subprocess.run(cmd, check=True)
        print("✅ Training completed successfully!")
        return 0
    except subprocess.CalledProcessError as e:
        print(f"❌ Training failed with exit code: {e.returncode}")
        return e.returncode

def main():
    parser = argparse.ArgumentParser(description="Run HiGenLM-Bacformer training with wandb")
    
    parser.add_argument("config", choices=["test", "small", "medium", "large"], 
                       help="Training configuration preset")
    parser.add_argument("--email", required=True, help="Email for NCBI queries")
    
    # Optional overrides
    parser.add_argument("--wandb-project", help="Override wandb project name")
    parser.add_argument("--wandb-run-name", help="Override wandb run name")
    parser.add_argument("--num-genomes", type=int, help="Override number of genomes")
    parser.add_argument("--num-epochs", type=int, help="Override number of epochs")
    parser.add_argument("--batch-size", type=int, help="Override batch size")
    parser.add_argument("--learning-rate", type=float, help="Override learning rate")
    parser.add_argument("--hidden-size", type=int, help="Override hidden size")
    
    args = parser.parse_args()
    
    # Extract overrides
    overrides = {k.replace('-', '_'): v for k, v in vars(args).items() 
                if v is not None and k not in ['config', 'email']}
    
    # Run training
    return run_training(args.config, args.email, **overrides)

if __name__ == "__main__":
    sys.exit(main())
