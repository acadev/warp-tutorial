#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Utility script for debugging HDF5 dataset issues.
"""

import os
import argparse
import logging
import h5py
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from hglm.data.dataset import GenomicHDF5Dataset

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("debug.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def debug_attention_mask(hdf5_path, sample_index=0):
    """
    Analyze the attention mask shape and values in the HDF5 file
    
    Args:
        hdf5_path: Path to the HDF5 file
        sample_index: Index of the sample to analyze
    """
    logger.info(f"Analyzing attention mask in {hdf5_path} at index {sample_index}")
    
    try:
        with h5py.File(hdf5_path, 'r') as h5_file:
            if 'attention_mask' not in h5_file:
                logger.error("No 'attention_mask' field found in HDF5 file")
                logger.info(f"Available fields: {list(h5_file.keys())}")
                return
                
            # Get attention mask
            attention_mask = h5_file['attention_mask'][sample_index]
            
            # Analyze shape and dtype
            logger.info(f"Attention mask shape: {attention_mask.shape}")
            logger.info(f"Attention mask dtype: {attention_mask.dtype}")
            
            # Analyze values
            logger.info(f"Min value: {np.min(attention_mask)}")
            logger.info(f"Max value: {np.max(attention_mask)}")
            logger.info(f"Unique values: {np.unique(attention_mask)}")
            logger.info(f"First 20 values: {attention_mask[:20]}")
            
            # Count non-zero values
            non_zero = np.count_nonzero(attention_mask)
            logger.info(f"Non-zero values: {non_zero} / {attention_mask.size} ({non_zero/attention_mask.size:.2%})")
            
            # Test compatibility with PyTorch's MultiheadAttention
            logger.info("Testing MultiheadAttention compatibility...")
            
            # Create a small test case
            embed_dim = 32
            num_heads = 4
            seq_len = min(attention_mask.shape[0], 1024)  # Limit to first 1024 tokens for testing
            batch_size = 1
            
            # Create a test attention layer
            attn = torch.nn.MultiheadAttention(embed_dim, num_heads)
            
            # Create random query, key, value tensors
            query = torch.randn(seq_len, batch_size, embed_dim)
            key = torch.randn(seq_len, batch_size, embed_dim)
            value = torch.randn(seq_len, batch_size, embed_dim)
            
            # Convert attention mask to tensor
            mask_tensor = torch.tensor(attention_mask[:seq_len]).unsqueeze(0)  # Add batch dimension
            
            # Try different mask formats
            logger.info("Testing with key_padding_mask (integer format)...")
            try:
                # Try with integer mask directly
                output = attn(query, key, value, key_padding_mask=mask_tensor)
                logger.info("SUCCESS: Integer mask worked directly")
            except Exception as e:
                logger.warning(f"Integer mask failed: {e}")
                
                # Try with bool mask (0 -> True for masking)
                logger.info("Testing with key_padding_mask (0->True bool format)...")
                try:
                    bool_mask = (mask_tensor == 0)
                    output = attn(query, key, value, key_padding_mask=bool_mask)
                    logger.info("SUCCESS: Bool mask worked (0 -> True)")
                except Exception as e:
                    logger.warning(f"Bool mask (0->True) failed: {e}")
                    
                    # Try with inverted bool mask (1 -> True for masking)
                    logger.info("Testing with key_padding_mask (1->True bool format)...")
                    try:
                        bool_mask_inv = (mask_tensor == 1)
                        output = attn(query, key, value, key_padding_mask=bool_mask_inv)
                        logger.info("SUCCESS: Bool mask worked (1 -> True)")
                    except Exception as e:
                        logger.warning(f"Bool mask (1->True) failed: {e}")
                        
                        # Try with float mask as attn_mask
                        logger.info("Testing with attn_mask (float format)...")
                        try:
                            float_mask = mask_tensor.float().unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, seq_len]
                            float_mask = float_mask.expand(batch_size, num_heads, seq_len, seq_len)
                            output = attn(query, key, value, attn_mask=float_mask)
                            logger.info("SUCCESS: Float attn_mask worked")
                        except Exception as e:
                            logger.error(f"All mask formats failed. Last error: {e}")
            
            # Visualize the attention mask
            plt.figure(figsize=(10, 5))
            plt.imshow(attention_mask[:100].reshape(1, -1), cmap='binary', aspect='auto')
            plt.colorbar()
            plt.title(f"Attention Mask (first 100 tokens)")
            plt.savefig("attention_mask.png")
            plt.close()
            
            logger.info("Attention mask analysis complete")
            
    except Exception as e:
        logger.error(f"Error analyzing attention mask: {e}")
        import traceback
        logger.error(traceback.format_exc())


def test_dataset_loading(hdf5_path, batch_size=2, num_workers=0):
    """
    Test loading the dataset with different worker configurations
    
    Args:
        hdf5_path: Path to the HDF5 file
        batch_size: Batch size for testing
        num_workers: Number of workers to test
    """
    logger.info(f"Testing dataset loading from {hdf5_path}")
    
    try:
        # Initialize dataset
        dataset = GenomicHDF5Dataset(
            hdf5_path=hdf5_path,
            split='train',
            use_hierarchical_masking=True
        )
        
        # Test __len__ method
        logger.info(f"Dataset length: {len(dataset)}")
        
        # Test __getitem__ method for a few indices
        for i in range(min(3, len(dataset))):
            logger.info(f"\nGetting item {i}:")
            try:
                item = dataset[i]
                logger.info(f"  ID: {item['id']}")
                logger.info(f"  Input IDs shape: {item['input_ids'].shape}")
                logger.info(f"  Input IDs range: [{item['input_ids'].min().item()}, {item['input_ids'].max().item()}]")
                logger.info(f"  Masked Input IDs shape: {item['masked_input_ids'].shape}")
                logger.info(f"  Attention mask shape: {item['attention_mask'].shape}")
                logger.info(f"  Labels shape: {item['labels'].shape}")
                
                # Count masked tokens
                masked_count = (item['masked_input_ids'] == dataset.mask_token_id).sum().item()
                original_count = (item['labels'] != -100).sum().item()
                logger.info(f"  Masked tokens: {masked_count}")
                logger.info(f"  Original tokens saved in labels: {original_count}")
                
                # Verify these match
                if masked_count != original_count:
                    logger.warning(f"  WARNING: Mismatch between masked tokens ({masked_count}) "
                          f"and original tokens saved ({original_count})")
                    
            except Exception as e:
                logger.error(f"  Error: {e}")
                import traceback
                logger.error(traceback.format_exc())
        
        # Test data loading with single-process DataLoader
        logger.info("\nTesting single-process DataLoader (num_workers=0):")
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        for i, batch in enumerate(loader):
            if i >= 2:  # Just check first two batches
                break
            logger.info(f"  Batch {i}: {batch['input_ids'].shape}")
            logger.info(f"  Input IDs range: [{batch['input_ids'].min().item()}, {batch['input_ids'].max().item()}]")
        
        # Test with multi-process DataLoader if requested
        if num_workers > 0:
            logger.info(f"\nTesting multi-process DataLoader (num_workers={num_workers}):")
            try:
                loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
                for i, batch in enumerate(loader):
                    if i >= 2:  # Just check first two batches
                        break
                    logger.info(f"  Batch {i}: {batch['input_ids'].shape}")
                    logger.info(f"  Input IDs range: [{batch['input_ids'].min().item()}, {batch['input_ids'].max().item()}]")
                logger.info("  Multi-process loading successful!")
            except Exception as e:
                logger.error(f"  Error with multi-process loading: {e}")
                import traceback
                logger.error(traceback.format_exc())
        
        logger.info("\nDataset loading test complete")
        
    except Exception as e:
        logger.error(f"Error testing dataset: {e}")
        import traceback
        logger.error(traceback.format_exc())


def analyze_hdf5_structure(hdf5_path):
    """
    Analyze the structure and content of an HDF5 file
    
    Args:
        hdf5_path: Path to the HDF5 file
    """
    logger.info(f"Analyzing HDF5 structure for {hdf5_path}")
    
    try:
        with h5py.File(hdf5_path, 'r') as h5_file:
            # Get top-level keys
            keys = list(h5_file.keys())
            logger.info(f"HDF5 top-level keys: {keys}")
            
            # Analyze each dataset
            for key in keys:
                item = h5_file[key]
                
                if isinstance(item, h5py.Dataset):
                    logger.info(f"\nDataset: {key}")
                    logger.info(f"  Shape: {item.shape}")
                    logger.info(f"  Dtype: {item.dtype}")
                    
                    # Sample data if possible
                    try:
                        if item.shape[0] > 0:
                            sample_idx = min(5, item.shape[0])
                            sample = item[:sample_idx]
                            
                            # Handle different data types
                            if item.dtype.kind == 'S':  # String
                                logger.info("  Sample values (strings):")
                                for i, val in enumerate(sample):
                                    decoded = val.decode('utf-8') if isinstance(val, bytes) else val
                                    logger.info(f"    [{i}]: {decoded}")
                            elif item.dtype.kind in ('i', 'u', 'f'):  # Numeric
                                logger.info("  Sample values (numeric):")
                                for i, val in enumerate(sample):
                                    if hasattr(val, 'shape') and val.shape:
                                        logger.info(f"    [{i}]: array of shape {val.shape}, "
                                                  f"range [{np.min(val)}, {np.max(val)}], "
                                                  f"unique values: {len(np.unique(val))}")
                                    else:
                                        logger.info(f"    [{i}]: {val}")
                            else:
                                logger.info(f"  Sample values: {sample}")
                            
                            # More detailed analysis for specific datasets
                            if key == 'input_ids':
                                # Find range of token IDs
                                if len(item.shape) > 1:
                                    sample_data = item[:min(100, item.shape[0])]
                                    min_val = np.min(sample_data)
                                    max_val = np.max(sample_data)
                                    unique_vals = np.unique(sample_data)
                                    logger.info(f"  Token ID range: [{min_val}, {max_val}]")
                                    logger.info(f"  Unique token IDs: {len(unique_vals)}")
                                    logger.info(f"  Token ID distribution: {unique_vals}")
                    except Exception as e:
                        logger.warning(f"  Error sampling data: {e}")
                
                elif isinstance(item, h5py.Group):
                    logger.info(f"\nGroup: {key}")
                    logger.info(f"  Subkeys: {list(item.keys())}")
            
            logger.info("\nHDF5 structure analysis complete")
            
    except Exception as e:
        logger.error(f"Error analyzing HDF5 structure: {e}")
        import traceback
        logger.error(traceback.format_exc())


def main():
    parser = argparse.ArgumentParser(description="Debug HDF5 dataset issues")
    
    parser.add_argument("--hdf5_path", type=str, required=True, 
                        help="Path to HDF5 file to analyze")
    parser.add_argument("--task", type=str, default="all",
                        choices=["attention", "loading", "structure", "all"],
                        help="Debug task to perform")
    parser.add_argument("--sample_index", type=int, default=0,
                        help="Sample index to analyze")
    parser.add_argument("--batch_size", type=int, default=2,
                        help="Batch size for testing DataLoader")
    parser.add_argument("--num_workers", type=int, default=0,
                        help="Number of workers for testing DataLoader")
    
    args = parser.parse_args()
    
    if args.task == "attention" or args.task == "all":
        debug_attention_mask(args.hdf5_path, args.sample_index)
    
    if args.task == "loading" or args.task == "all":
        test_dataset_loading(args.hdf5_path, args.batch_size, args.num_workers)
    
    if args.task == "structure" or args.task == "all":
        analyze_hdf5_structure(args.hdf5_path)


if __name__ == "__main__":
    main()
