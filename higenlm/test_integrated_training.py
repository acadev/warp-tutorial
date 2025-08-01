#!/usr/bin/env python3
"""
Test Integrated Training Script

This script tests the CombinedGenomeModel with the BV-BRC dataset
and demonstrates the integrated training pipeline.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import logging
import sys
import os
import h5py
import numpy as np

# Add the hglm module to path
sys.path.append('/Users/ramanathana/Work/higenlm')

from hglm.model.combined_model import CombinedGenomeModel
from hglm.data.combined_dataset import CombinedGenomeDataset

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def inspect_dataset(dataset_path: str):
    """Inspect the HDF5 dataset structure and content."""
    logger.info(f"Inspecting dataset: {dataset_path}")
    
    with h5py.File(dataset_path, 'r') as f:
        logger.info(f"Dataset attributes: {dict(f.attrs)}")
        logger.info(f"Available datasets: {list(f.keys())}")
        
        # Check shapes
        for key in f.keys():
            if hasattr(f[key], 'shape'):
                logger.info(f"{key} shape: {f[key].shape}")
            else:
                logger.info(f"{key} length: {len(f[key])}")
        
        # Sample data
        if len(f['id']) > 0:
            sample_id = f['id'][0].decode()
            sample_input_ids = f['input_ids'][0]
            sample_attention_mask = f['attention_mask'][0]
            sample_proteins = f['protein_sequences'][0].decode()
            
            logger.info(f"Sample genome ID: {sample_id}")
            logger.info(f"Sample input_ids: {sample_input_ids[:20]}... (first 20 tokens)")
            logger.info(f"Sample attention_mask sum: {sample_attention_mask.sum()}")
            logger.info(f"Sample proteins length: {len(sample_proteins)}")

def test_dataset_loading():
    """Test loading the dataset with CombinedGenomeDataset."""
    dataset_path = "./bvbrc_dataset/integrated_dataset.h5"
    
    logger.info("Testing dataset loading...")
    
    try:
        # Create dataset
        dataset = CombinedGenomeDataset(dataset_path)
        logger.info(f"Dataset loaded successfully. Length: {len(dataset)}")
        
        # Test getting a sample
        try:
            sample = dataset[0]
            logger.info(f"Sample keys: {list(sample.keys())}")
            
            for key, value in sample.items():
                if value is None:
                    logger.error(f"Found None value for key: {key}")
                elif torch.is_tensor(value):
                    logger.info(f"{key} shape: {value.shape}, dtype: {value.dtype}")
                else:
                    logger.info(f"{key}: {type(value)} - {str(value)[:100]}...")
        except Exception as e:
            logger.error(f"Error getting sample: {e}")
            import traceback
            traceback.print_exc()
            return None
        
        return dataset
        
    except Exception as e:
        logger.error(f"Error loading dataset: {e}")
        return None

def test_model_initialization():
    """Test initializing the CombinedGenomeModel."""
    logger.info("Testing model initialization...")
    
    try:
        # Import BacformerConfig
        from bacformer.modeling.modeling_base import BacformerConfig
        
        # Create Bacformer config
        # Use 480 to match ESM-2 protein embedding dimension
        bacformer_config = BacformerConfig(
            hidden_size=480,
            num_hidden_layers=4,
            num_attention_heads=8,
            intermediate_size=1024,
            max_position_embeddings=10000
        )
        
        model = CombinedGenomeModel(
            vocab_size=5,  # A, C, G, T, N
            embedding_dim=256,
            config=bacformer_config
        )
        
        logger.info("Model initialized successfully")
        logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        return model
        
    except Exception as e:
        logger.error(f"Error initializing model: {e}")
        return None

def test_forward_pass(model, dataset):
    """Test a forward pass through the model."""
    logger.info("Testing forward pass...")
    
    try:
        # Create data loader
        dataloader = DataLoader(dataset, batch_size=2, shuffle=False)
        
        # Get a batch
        batch = next(iter(dataloader))
        logger.info(f"Batch keys: {list(batch.keys())}")
        
        for key, value in batch.items():
            if torch.is_tensor(value):
                logger.info(f"Batch {key} shape: {value.shape}")
        
        # Set model to eval mode
        model.eval()
        
        # Forward pass
        with torch.no_grad():
            outputs = model(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
                protein_embeddings=batch['protein_embeddings']
            )
        
        logger.info("Forward pass successful!")
        logger.info(f"Output keys: {list(outputs.keys())}")
        
        for key, value in outputs.items():
            if torch.is_tensor(value):
                logger.info(f"Output {key} shape: {value.shape}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error in forward pass: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_training_step(model, dataset):
    """Test a training step."""
    logger.info("Testing training step...")
    
    try:
        # Create data loader
        dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
        
        # Setup optimizer and loss
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        criterion = nn.CrossEntropyLoss()
        
        # Set model to train mode
        model.train()
        
        # Get a batch
        batch = next(iter(dataloader))
        
        # Forward pass
        outputs = model(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            protein_embeddings=batch['protein_embeddings']
        )
        
        # Create dummy targets for demonstration
        # In real training, these would come from the dataset
        batch_size, seq_len, hidden_dim = outputs['combined_representation'].shape
        targets = torch.randint(0, 5, (batch_size, seq_len))
        
        # Add a prediction head for demonstration
        pred_head = nn.Linear(hidden_dim, 5)  # 5 classes for nucleotides
        logits = pred_head(outputs['combined_representation'])
        
        # Calculate loss
        loss = criterion(logits.view(-1, logits.size(-1)), targets.view(-1))
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        logger.info(f"Training step successful! Loss: {loss.item():.4f}")
        return True
        
    except Exception as e:
        logger.error(f"Error in training step: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main testing function."""
    logger.info("Starting integrated training test...")
    
    # Check if dataset exists
    dataset_path = "./bvbrc_dataset/integrated_dataset.h5"
    if not os.path.exists(dataset_path):
        logger.error(f"Dataset not found: {dataset_path}")
        logger.error("Please run create_bvbrc_dataset.py first")
        return
    
    # Inspect dataset
    inspect_dataset(dataset_path)
    
    # Test dataset loading
    dataset = test_dataset_loading()
    if dataset is None:
        logger.error("Dataset loading failed. Stopping tests.")
        return
    
    # Test model initialization
    model = test_model_initialization()
    if model is None:
        logger.error("Model initialization failed. Stopping tests.")
        return
    
    # Test forward pass
    forward_success = test_forward_pass(model, dataset)
    if not forward_success:
        logger.error("Forward pass failed. Stopping tests.")
        return
    
    # Test training step
    training_success = test_training_step(model, dataset)
    if not training_success:
        logger.error("Training step failed.")
        return
    
    logger.info("All tests passed successfully!")
    logger.info("The integrated HiGenLM-Bacformer model is ready for training!")

if __name__ == "__main__":
    main()
