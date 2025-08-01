#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Example script for training a hierarchical genome language model.
"""

import os
import argparse
import logging
import torch
from hglm.data.dataset import GenomicHDF5Dataset, analyze_token_distribution
from hglm.models.hierarchical import HierarchicalGenomeModel
from hglm.training.trainer import HierarchicalTrainer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("training.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train a hierarchical genome language model")
    
    # Data arguments
    parser.add_argument("--hdf5_path", type=str, required=True, 
                        help="Path to HDF5 file containing genome data")
    parser.add_argument("--output_dir", type=str, default="output",
                        help="Directory to save model checkpoints and logs")
    
    # Model arguments
    parser.add_argument("--vocab_size", type=int, default=None,
                        help="Vocabulary size (default: auto-detect from data)")
    parser.add_argument("--embedding_dim", type=int, default=256,
                        help="Dimension of embeddings")
    parser.add_argument("--local_window_size", type=int, default=512,
                        help="Size of local attention window")
    parser.add_argument("--num_local_layers", type=int, default=3,
                        help="Number of local attention layers")
    parser.add_argument("--num_intermediate_layers", type=int, default=2,
                        help="Number of intermediate attention layers")
    parser.add_argument("--num_global_layers", type=int, default=2,
                        help="Number of global attention layers")
    
    # Training arguments
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Batch size for training")
    parser.add_argument("--learning_rate", type=float, default=5e-5,
                        help="Learning rate")
    parser.add_argument("--num_epochs", type=int, default=10,
                        help="Number of training epochs")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2,
                        help="Number of steps for gradient accumulation")
    parser.add_argument("--num_workers", type=int, default=0,
                        help="Number of dataloader workers (0 for debugging)")
    parser.add_argument("--checkpoint_steps", type=int, default=500,
                        help="Number of steps between checkpoints")
    parser.add_argument("--no_hierarchical_masking", action="store_false",
                        dest="hierarchical_masking", 
                        help="Disable hierarchical masking")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Analyze token distribution
    logger.info("Analyzing token distribution in HDF5 file...")
    token_analysis = analyze_token_distribution(args.hdf5_path, output_dir=args.output_dir)
    
    # Set vocab_size if not provided
    if args.vocab_size is None and token_analysis:
        args.vocab_size = token_analysis['recommended_vocab_size']
        logger.info(f"Setting vocab_size to {args.vocab_size} based on token analysis")
    elif args.vocab_size is None:
        args.vocab_size = 256
        logger.warning(f"Could not analyze token distribution. Using default vocab_size: {args.vocab_size}")
    
    # Create datasets
    logger.info("Creating training and validation datasets...")
    train_dataset = GenomicHDF5Dataset(
        hdf5_path=args.hdf5_path,
        split='train',
        use_hierarchical_masking=args.hierarchical_masking,
        random_seed=args.seed
    )
    
    val_dataset = GenomicHDF5Dataset(
        hdf5_path=args.hdf5_path,
        split='val',
        use_hierarchical_masking=args.hierarchical_masking,
        random_seed=args.seed
    )
    
    # Create model
    logger.info(f"Creating model with vocab_size={args.vocab_size}, embedding_dim={args.embedding_dim}")
    model = HierarchicalGenomeModel(
        vocab_size=args.vocab_size,
        embedding_dim=args.embedding_dim,
        local_window_size=args.local_window_size,
        num_local_layers=args.num_local_layers,
        num_intermediate_layers=args.num_intermediate_layers,
        num_global_layers=args.num_global_layers
    )
    
    # Create trainer
    trainer = HierarchicalTrainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_epochs=args.num_epochs,
        num_workers=args.num_workers,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        checkpoint_steps=args.checkpoint_steps,
        random_seed=args.seed
    )
    
    # Train model
    logger.info("Starting training...")
    trainer.train()
    
    logger.info("Training completed!")


if __name__ == "__main__":
    main()
