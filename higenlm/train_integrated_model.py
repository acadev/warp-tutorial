#!/usr/bin/env python3
"""
Training Pipeline for Integrated HiGenLM-Bacformer Model

This script sets up and runs training for the integrated model using
10 genomes downloaded in Bacformer style.
"""

import os
import sys
import logging
import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import h5py
import numpy as np
from transformers import get_linear_schedule_with_warmup
from functools import partial

# Wandb integration
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    logging.warning("wandb not available, logging will be limited")

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from hglm.data.bacformer_dataset_creator import BacformerDatasetCreator
from hglm.data.integrated_dataset import IntegratedGenomeDataset, collate_integrated_batch
from hglm.model.simple_combined_model import SimpleCombinedGenomeModel

# Try to import Bacformer components
try:
    from bacformer.modeling import (
        SPECIAL_TOKENS_DICT,
        BacformerTrainer,
        collate_genome_samples,
    )
    from bacformer.pp import (
        generate_protein_embeddings,
        load_plm,
        dataset_col_to_bacformer_inputs
    )
    BACFORMER_AVAILABLE = True
except ImportError:
    BACFORMER_AVAILABLE = False
    logging.warning("Bacformer not available, using alternative approach")

logger = logging.getLogger(__name__)

class IntegratedModelTrainer:
    """Trainer for the integrated HiGenLM-Bacformer model"""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Initialize models
        self.model = None
        self.optimizer = None
        self.scheduler = None
        
        # Initialize data
        self.train_dataset = None
        self.val_dataset = None
        self.train_loader = None
        self.val_loader = None
        
        # Initialize wandb if available and requested
        self.use_wandb = WANDB_AVAILABLE and getattr(config, 'use_wandb', True)
        if self.use_wandb:
            self.init_wandb()
    
    def init_wandb(self):
        """Initialize Weights & Biases logging"""
        try:
            # Configuration for wandb
            wandb_config = {
                # Data configuration
                'num_genomes': getattr(self.config, 'num_genomes', 10),
                'max_genomic_length': getattr(self.config, 'max_genomic_length', 50000),
                'max_proteins': getattr(self.config, 'max_proteins', 1000),
                
                # Model configuration
                'vocab_size': 5,
                'hidden_size': getattr(self.config, 'hidden_size', 256),
                'protein_embedding_dim': 480,
                'fusion_method': 'attention',
                
                # Training configuration
                'batch_size': getattr(self.config, 'batch_size', 4),
                'num_epochs': getattr(self.config, 'num_epochs', 10),
                'learning_rate': getattr(self.config, 'learning_rate', 5e-5),
                'weight_decay': getattr(self.config, 'weight_decay', 0.01),
                'num_workers': getattr(self.config, 'num_workers', 4),
                
                # System configuration
                'device': str(self.device),
                'bacformer_available': BACFORMER_AVAILABLE,
            }
            
            # Initialize wandb run
            wandb.init(
                project=getattr(self.config, 'wandb_project', 'higenlm-bacformer-integration'),
                name=getattr(self.config, 'wandb_run_name', None),
                tags=getattr(self.config, 'wandb_tags', ['integration', 'genomics', 'protein']),
                config=wandb_config,
                dir=getattr(self.config, 'output_dir', 'outputs')
            )
            
            logger.info("Wandb initialized successfully")
            
        except Exception as e:
            logger.warning(f"Failed to initialize wandb: {e}")
            self.use_wandb = False
    
    def log_metrics(self, metrics, step=None, prefix=""):
        """Log metrics to wandb and console"""
        if self.use_wandb:
            try:
                # Add prefix to metric names if provided
                wandb_metrics = {f"{prefix}{k}" if prefix else k: v for k, v in metrics.items()}
                if step is not None:
                    wandb_metrics['step'] = step
                wandb.log(wandb_metrics)
            except Exception as e:
                logger.warning(f"Failed to log metrics to wandb: {e}")
    
    def log_model_info(self):
        """Log model architecture and parameter information"""
        if self.use_wandb and self.model is not None:
            try:
                # Count parameters by component
                total_params = sum(p.numel() for p in self.model.parameters())
                trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
                
                # Component-specific parameter counts
                higenlm_params = sum(p.numel() for p in self.model.higenlm.parameters())
                protein_proj_params = sum(p.numel() for p in self.model.protein_projection.parameters())
                fusion_params = 0
                if hasattr(self.model, 'fusion_attention'):
                    fusion_params = sum(p.numel() for p in self.model.fusion_attention.parameters())
                elif hasattr(self.model, 'fusion_layer'):
                    fusion_params = sum(p.numel() for p in self.model.fusion_layer.parameters())
                output_params = sum(p.numel() for p in self.model.output_projection.parameters())
                
                model_info = {
                    'model/total_parameters': total_params,
                    'model/trainable_parameters': trainable_params,
                    'model/higenlm_parameters': higenlm_params,
                    'model/protein_projection_parameters': protein_proj_params,
                    'model/fusion_parameters': fusion_params,
                    'model/output_parameters': output_params,
                    'model/parameter_ratio_higenlm': higenlm_params / total_params,
                    'model/parameter_ratio_fusion': fusion_params / total_params,
                }
                
                wandb.log(model_info)
                logger.info(f"Model has {total_params:,} total parameters ({trainable_params:,} trainable)")
                
            except Exception as e:
                logger.warning(f"Failed to log model info to wandb: {e}")
    
    def prepare_dataset(self):
        """Prepare the training dataset"""
        logger.info("Preparing dataset...")
        
        # Create dataset if it doesn't exist
        dataset_path = Path(self.config.data_dir) / "bacformer_training_dataset.h5"
        
        if not dataset_path.exists():
            logger.info("Dataset not found, creating new dataset...")
            creator = BacformerDatasetCreator(
                email=self.config.email,
                output_dir=self.config.data_dir
            )
            dataset_path = creator.create_training_dataset(limit=self.config.num_genomes)
        
        logger.info(f"Loading dataset from {dataset_path}")
        
        # Load dataset
        with h5py.File(dataset_path, 'r') as f:
            genomes_group = f['genomes']
            
            # Prepare data for combined dataset
            genomic_sequences = []
            protein_sequences_list = []
            
            for genome_key in genomes_group.keys():
                genome_group = genomes_group[genome_key]
                
                # Get genomic sequence (decode from integers)
                encoded_seq = genome_group['genomic_sequence'][:]
                genomic_seq = self._decode_nucleotide_sequence(encoded_seq)
                genomic_sequences.append(genomic_seq)
                
                # Get protein sequences
                protein_seqs = [seq.decode('utf-8') for seq in genome_group['protein_sequences']]
                protein_sequences_list.append(protein_seqs)
        
        # Create combined datasets using the HDF5 file
        self.train_dataset = IntegratedGenomeDataset(
            hdf5_path=str(dataset_path),
            split='train',
            max_genomic_length=getattr(self.config, 'max_genomic_length', 50000)
        )
        
        self.val_dataset = IntegratedGenomeDataset(
            hdf5_path=str(dataset_path),
            split='val',
            max_genomic_length=getattr(self.config, 'max_genomic_length', 50000)
        )
        
        logger.info(f"Dataset prepared: {len(self.train_dataset)} training, {len(self.val_dataset)} validation samples")
        
        # Create data loaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            collate_fn=collate_integrated_batch
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            collate_fn=collate_integrated_batch
        )
    
    def _decode_nucleotide_sequence(self, encoded_seq):
        """Decode integer-encoded nucleotide sequence back to string"""
        decoding = {0: 'A', 1: 'C', 2: 'G', 3: 'T', 4: 'N'}
        return ''.join([decoding.get(int(code), 'N') for code in encoded_seq])
    
    def _collate_fn(self, batch):
        """Custom collate function for our integrated model"""
        # Extract data from batch
        genomic_sequences = []
        protein_embeddings = []
        
        for item in batch:
            genomic_sequences.append(item['genomic_sequence'])
            protein_embeddings.append(item['protein_embeddings'])
        
        # Pad genomic sequences
        max_genomic_len = max(len(seq) for seq in genomic_sequences)
        padded_genomic = torch.zeros(len(batch), max_genomic_len, dtype=torch.long)
        
        for i, seq in enumerate(genomic_sequences):
            padded_genomic[i, :len(seq)] = seq
        
        # Pad protein embeddings
        max_proteins = max(emb.shape[0] for emb in protein_embeddings)
        embed_dim = protein_embeddings[0].shape[1]
        padded_proteins = torch.zeros(len(batch), max_proteins, embed_dim)
        
        for i, emb in enumerate(protein_embeddings):
            padded_proteins[i, :emb.shape[0]] = emb
        
        return {
            'genomic_sequence': padded_genomic,
            'protein_embeddings': padded_proteins
        }
    
    def initialize_model(self):
        """Initialize the integrated model"""
        logger.info("Initializing integrated model...")
        
        # Model parameters
        vocab_size = 5  # A, C, G, T, N
        embedding_dim = getattr(self.config, 'hidden_size', 256)
        protein_embedding_dim = 480  # ESM-2 t12 35M dimension
        
        self.model = SimpleCombinedGenomeModel(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            protein_embedding_dim=protein_embedding_dim,
            fusion_method='attention'
        )
        self.model.to(self.device)
        
        logger.info(f"Model initialized with {sum(p.numel() for p in self.model.parameters()):,} parameters")
        
        # Initialize optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        
        # Initialize scheduler
        total_steps = len(self.train_loader) * self.config.num_epochs
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=int(0.1 * total_steps),
            num_training_steps=total_steps
        )
        
        # Log model information to wandb
        self.log_model_info()
    
    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        for batch_idx, batch in enumerate(self.train_loader):
            # Move to device
            genomic_seq = batch['genomic_sequence'].to(self.device)
            protein_emb = batch['protein_embeddings'].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            try:
                outputs = self.model(
                    genomic_sequence=genomic_seq,
                    protein_embeddings=protein_emb
                )
                
                # Simple self-supervised loss: predict next nucleotide
                targets = genomic_seq[:, 1:].contiguous()
                predictions = outputs['logits'][:, :-1].contiguous()
                
                loss = nn.CrossEntropyLoss(ignore_index=0)(
                    predictions.view(-1, predictions.size(-1)),
                    targets.view(-1)
                )
                
                # Backward pass
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                self.scheduler.step()
                
                total_loss += loss.item()
                num_batches += 1
                
                if batch_idx % self.config.log_interval == 0:
                    current_lr = self.scheduler.get_last_lr()[0]
                    logger.info(
                        f"Epoch {epoch}, Batch {batch_idx}/{len(self.train_loader)}, "
                        f"Loss: {loss.item():.4f}, LR: {current_lr:.2e}"
                    )
                    
                    # Log batch metrics to wandb
                    step = (epoch - 1) * len(self.train_loader) + batch_idx
                    self.log_metrics({
                        'train/batch_loss': loss.item(),
                        'train/learning_rate': current_lr,
                        'train/epoch': epoch
                    }, step=step)
                    
            except Exception as e:
                logger.error(f"Error in training batch {batch_idx}: {e}")
                continue
        
        avg_loss = total_loss / max(num_batches, 1)
        logger.info(f"Epoch {epoch} training completed. Average loss: {avg_loss:.4f}")
        return avg_loss
    
    def validate(self, epoch):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                genomic_seq = batch['genomic_sequence'].to(self.device)
                protein_emb = batch['protein_embeddings'].to(self.device)
                
                try:
                    outputs = self.model(
                        genomic_sequence=genomic_seq,
                        protein_embeddings=protein_emb
                    )
                    
                    # Same loss as training
                    targets = genomic_seq[:, 1:].contiguous()
                    predictions = outputs['logits'][:, :-1].contiguous()
                    
                    loss = nn.CrossEntropyLoss(ignore_index=0)(
                        predictions.view(-1, predictions.size(-1)),
                        targets.view(-1)
                    )
                    
                    total_loss += loss.item()
                    num_batches += 1
                    
                except Exception as e:
                    logger.error(f"Error in validation batch: {e}")
                    continue
        
        avg_loss = total_loss / max(num_batches, 1)
        logger.info(f"Epoch {epoch} validation completed. Average loss: {avg_loss:.4f}")
        return avg_loss
    
    def train(self):
        """Full training loop"""
        logger.info("Starting training...")
        
        best_val_loss = float('inf')
        
        for epoch in range(1, self.config.num_epochs + 1):
            logger.info(f"Starting epoch {epoch}/{self.config.num_epochs}")
            
            # Train
            train_loss = self.train_epoch(epoch)
            
            # Validate
            val_loss = self.validate(epoch)
            
            # Log epoch-level metrics to wandb
            self.log_metrics({
                'train/epoch_loss': train_loss,
                'val/epoch_loss': val_loss,
                'epoch': epoch,
                'best_val_loss': min(best_val_loss, val_loss)
            })
            
            # Save checkpoint if best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_checkpoint(epoch, is_best=True)
                logger.info(f"New best model saved with validation loss: {val_loss:.4f}")
                
                # Log best model checkpoint to wandb
                if self.use_wandb:
                    try:
                        checkpoint_path = Path(self.config.output_dir) / "checkpoints" / "best_model.pt"
                        wandb.save(str(checkpoint_path))
                    except Exception as e:
                        logger.warning(f"Failed to save checkpoint to wandb: {e}")
            
            # Save regular checkpoint
            if epoch % self.config.save_interval == 0:
                self.save_checkpoint(epoch, is_best=False)
        
        logger.info("Training completed!")
    
    def save_checkpoint(self, epoch, is_best=False):
        """Save model checkpoint"""
        checkpoint_dir = Path(self.config.output_dir) / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'config': self.config.__dict__
        }
        
        if is_best:
            torch.save(checkpoint, checkpoint_dir / "best_model.pt")
        
        torch.save(checkpoint, checkpoint_dir / f"checkpoint_epoch_{epoch}.pt")


def create_test_script():
    """Create a simple test script for the training pipeline"""
    test_script_path = Path(__file__).parent / "test_training_pipeline.py"
    
    test_script_content = '''#!/usr/bin/env python3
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
        
        print("\\n✅ Training pipeline test completed successfully!")
        
    except Exception as e:
        print(f"\\n❌ Training pipeline test failed: {e}")
        raise

if __name__ == "__main__":
    main()
'''
    
    with open(test_script_path, 'w') as f:
        f.write(test_script_content)
    
    return str(test_script_path)


def main():
    parser = argparse.ArgumentParser(description="Train integrated HiGenLM-Bacformer model")
    
    # Data arguments
    parser.add_argument("--email", required=True, help="Email for NCBI queries")
    parser.add_argument("--data-dir", default="test_data", help="Data directory")
    parser.add_argument("--num-genomes", type=int, default=10, help="Number of genomes")
    
    # Model arguments
    parser.add_argument("--hidden-size", type=int, default=512, help="Hidden size")
    parser.add_argument("--num-layers", type=int, default=6, help="Number of layers")
    parser.add_argument("--num-heads", type=int, default=8, help="Number of attention heads")
    parser.add_argument("--intermediate-size", type=int, default=2048, help="Intermediate size")
    parser.add_argument("--max-genomic-length", type=int, default=50000, help="Max genomic length")
    parser.add_argument("--max-proteins", type=int, default=1000, help="Max proteins")
    
    # Bacformer specific arguments
    parser.add_argument("--bacformer-hidden-size", type=int, default=256, help="Bacformer hidden size")
    parser.add_argument("--bacformer-num-layers", type=int, default=4, help="Bacformer num layers")
    parser.add_argument("--bacformer-num-heads", type=int, default=4, help="Bacformer num heads")
    parser.add_argument("--output-dim", type=int, default=512, help="Output dimension")
    
    # Training arguments
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--num-epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--learning-rate", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of workers")
    parser.add_argument("--log-interval", type=int, default=10, help="Log interval")
    parser.add_argument("--save-interval", type=int, default=5, help="Save interval")
    parser.add_argument("--output-dir", default="outputs", help="Output directory")
    
    # Wandb arguments
    parser.add_argument("--use-wandb", action="store_true", help="Enable wandb logging")
    parser.add_argument("--wandb-project", default="higenlm-bacformer-integration", help="Wandb project name")
    parser.add_argument("--wandb-run-name", help="Wandb run name")
    parser.add_argument("--wandb-tags", nargs="*", default=["integration", "genomics", "protein"], help="Wandb tags")
    
    # Other arguments
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")
    parser.add_argument("--create-test", action="store_true", help="Create test script and exit")
    
    args = parser.parse_args()
    
    if args.create_test:
        test_script = create_test_script()
        print(f"✅ Test script created: {test_script}")
        return
    
    # Set up logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=level, format='%(levelname)s:%(name)s:%(message)s')
    
    # Create trainer and run
    trainer = IntegratedModelTrainer(args)
    
    try:
        trainer.prepare_dataset()
        trainer.initialize_model()
        trainer.train()
        print("✅ Training completed successfully!")
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
