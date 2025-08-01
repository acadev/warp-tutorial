#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Tests for the HDF5 dataset implementation.
"""

import os
import pytest
import tempfile
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from hglm.data.dataset import GenomicHDF5Dataset, analyze_token_distribution


def create_test_hdf5_file():
    """Create a temporary HDF5 file for testing"""
    temp_dir = tempfile.mkdtemp()
    temp_path = os.path.join(temp_dir, "test_data.h5")
    
    # Create small test dataset
    with h5py.File(temp_path, 'w') as h5_file:
        # Create 10 samples with 100 tokens each
        n_samples = 10
        seq_len = 100
        
        # Input IDs (0-4 for A, C, G, T, N)
        input_ids = np.random.randint(0, 5, size=(n_samples, seq_len))
        h5_file.create_dataset('input_ids', data=input_ids)
        
        # Attention mask (1 for tokens, 0 for padding)
        attention_mask = np.ones((n_samples, seq_len))
        # Add some padding to the end of each sample
        for i in range(n_samples):
            pad_len = np.random.randint(0, 20)
            if pad_len > 0:
                attention_mask[i, -pad_len:] = 0
                input_ids[i, -pad_len:] = 0  # Also zero out input IDs for padding
        h5_file.create_dataset('attention_mask', data=attention_mask)
        
        # Sample IDs
        ids = [f"sample_{i}" for i in range(n_samples)]
        dt = h5py.special_dtype(vlen=str)
        id_dataset = h5_file.create_dataset('id', (n_samples,), dtype=dt)
        for i, id_str in enumerate(ids):
            id_dataset[i] = id_str
        
        # Optional description field
        descriptions = [f"Description for sample {i}" for i in range(n_samples)]
        desc_dataset = h5_file.create_dataset('description', (n_samples,), dtype=dt)
        for i, desc in enumerate(descriptions):
            desc_dataset[i] = desc
    
    return temp_path


@pytest.fixture
def test_hdf5_path():
    """Fixture to provide a test HDF5 file and clean it up after tests"""
    temp_path = create_test_hdf5_file()
    yield temp_path
    # Clean up
    if os.path.exists(temp_path):
        os.remove(temp_path)


def test_dataset_init(test_hdf5_path):
    """Test dataset initialization"""
    dataset = GenomicHDF5Dataset(
        hdf5_path=test_hdf5_path,
        split='train'
    )
    
    # Should have 8 samples (80% of 10)
    assert len(dataset) == 8


def test_dataset_getitem(test_hdf5_path):
    """Test getting items from the dataset"""
    dataset = GenomicHDF5Dataset(
        hdf5_path=test_hdf5_path,
        split='train'
    )
    
    # Get first item
    item = dataset[0]
    
    # Check keys
    assert 'id' in item
    assert 'input_ids' in item
    assert 'masked_input_ids' in item
    assert 'attention_mask' in item
    assert 'labels' in item
    assert 'description' in item
    
    # Check shapes
    assert isinstance(item['input_ids'], torch.Tensor)
    assert isinstance(item['masked_input_ids'], torch.Tensor)
    assert isinstance(item['attention_mask'], torch.Tensor)
    assert isinstance(item['labels'], torch.Tensor)
    
    # Check that some tokens are masked
    mask_token_id = dataset.mask_token_id
    num_masked = (item['masked_input_ids'] == mask_token_id).sum().item()
    assert num_masked > 0
    
    # Check that masked tokens have corresponding labels
    num_labels = (item['labels'] != -100).sum().item()
    assert num_labels == num_masked


def test_dataset_splits(test_hdf5_path):
    """Test dataset splits"""
    # Train split
    train_dataset = GenomicHDF5Dataset(
        hdf5_path=test_hdf5_path,
        split='train',
        split_ratio={'train': 0.6, 'val': 0.2, 'test': 0.2}
    )
    
    # Val split
    val_dataset = GenomicHDF5Dataset(
        hdf5_path=test_hdf5_path,
        split='val',
        split_ratio={'train': 0.6, 'val': 0.2, 'test': 0.2}
    )
    
    # Test split
    test_dataset = GenomicHDF5Dataset(
        hdf5_path=test_hdf5_path,
        split='test',
        split_ratio={'train': 0.6, 'val': 0.2, 'test': 0.2}
    )
    
    # Check sizes
    assert len(train_dataset) == 6  # 60% of 10
    assert len(val_dataset) == 2    # 20% of 10
    assert len(test_dataset) == 2   # 20% of 10


def test_dataloader_compatibility(test_hdf5_path):
    """Test compatibility with PyTorch DataLoader"""
    dataset = GenomicHDF5Dataset(
        hdf5_path=test_hdf5_path,
        split='train'
    )
    
    # Create DataLoader with single worker
    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0
    )
    
    # Iterate through batches
    for batch in loader:
        # Check batch keys
        assert 'input_ids' in batch
        assert 'masked_input_ids' in batch
        assert 'attention_mask' in batch
        assert 'labels' in batch
        
        # Check batch shapes
        assert batch['input_ids'].shape[0] == 2  # Batch size 2
        assert batch['masked_input_ids'].shape[0] == 2
        assert batch['attention_mask'].shape[0] == 2
        assert batch['labels'].shape[0] == 2
        
        # Only check first batch
        break


def test_hierarchical_masking(test_hdf5_path):
    """Test hierarchical masking strategy"""
    # Create dataset with hierarchical masking
    dataset = GenomicHDF5Dataset(
        hdf5_path=test_hdf5_path,
        split='train',
        use_hierarchical_masking=True
    )
    
    # Get multiple items
    num_samples = min(5, len(dataset))
    mask_patterns = []
    
    for i in range(num_samples):
        item = dataset[i]
        
        # Find masked positions
        mask_token_id = dataset.mask_token_id
        masked_positions = (item['masked_input_ids'] == mask_token_id).nonzero(as_tuple=True)[0]
        
        # Check consecutive masks (indicative of intermediate/global masking)
        consecutive_masks = 0
        current_run = 0
        
        for j in range(1, len(masked_positions)):
            if masked_positions[j] == masked_positions[j-1] + 1:
                current_run += 1
            else:
                consecutive_masks = max(consecutive_masks, current_run)
                current_run = 0
        
        consecutive_masks = max(consecutive_masks, current_run)
        mask_patterns.append((len(masked_positions), consecutive_masks))
    
    # At least one sample should have consecutive masks
    assert any(pattern[1] > 0 for pattern in mask_patterns)


def test_token_distribution_analysis(test_hdf5_path):
    """Test token distribution analysis function"""
    analysis = analyze_token_distribution(test_hdf5_path)
    
    assert analysis is not None
    assert 'min_token' in analysis
    assert 'max_token' in analysis
    assert 'unique_tokens' in analysis
    assert 'counts' in analysis
    assert 'recommended_vocab_size' in analysis
    
    # Check recommended vocab size
    assert analysis['recommended_vocab_size'] >= analysis['max_token'] + 1


if __name__ == "__main__":
    # Run tests manually
    test_path = create_test_hdf5_file()
    try:
        test_dataset_init(test_path)
        test_dataset_getitem(test_path)
        test_dataset_splits(test_path)
        test_dataloader_compatibility(test_path)
        test_hierarchical_masking(test_path)
        test_token_distribution_analysis(test_path)
        print("All tests passed!")
    finally:
        if os.path.exists(test_path):
            os.remove(test_path)
