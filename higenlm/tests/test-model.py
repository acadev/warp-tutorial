#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Tests for the hierarchical genome model.
"""

import pytest
import torch
import tempfile
import os
import numpy as np

from hglm.model.hierarchical import HierarchicalGenomeModel
from hglm.model.attention import LocalAttentionBlock, GlobalAttentionBlock
from hglm.model.pooling import HierarchicalPooling


def test_model_init():
    """Test model initialization with default parameters"""
    model = HierarchicalGenomeModel()
    
    # Check components exist
    assert hasattr(model, 'input_embedding')
    assert hasattr(model, 'local_layers')
    assert hasattr(model, 'intermediate_pooling')
    assert hasattr(model, 'intermediate_layers')
    assert hasattr(model, 'global_pooling')
    assert hasattr(model, 'global_layers')
    assert hasattr(model, 'output_layer')
    
    # Check default parameters
    assert model.vocab_size == 5
    assert model.embedding_dim == 256
    assert len(model.local_layers) == 3
    assert len(model.intermediate_layers) == 2
    assert len(model.global_layers) == 2


def test_model_custom_params():
    """Test model initialization with custom parameters"""
    model = HierarchicalGenomeModel(
        vocab_size=10,
        embedding_dim=128,
        num_local_layers=2,
        num_intermediate_layers=1,
        num_global_layers=1
    )
    
    # Check custom parameters
    assert model.vocab_size == 10
    assert model.embedding_dim == 128
    assert len(model.local_layers) == 2
    assert len(model.intermediate_layers) == 1
    assert len(model.global_layers) == 1


def test_model_forward():
    """Test model forward pass with small input"""
    model = HierarchicalGenomeModel(
        vocab_size=5,
        embedding_dim=32,  # Smaller for testing
        num_local_layers=1,
        num_intermediate_layers=1,
        num_global_layers=1
    )
    
    # Create small batch of data
    batch_size = 2
    seq_len = 64
    input_ids = torch.randint(0, 5, (batch_size, seq_len))
    attention_mask = torch.ones((batch_size, seq_len))
    
    # Forward pass
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    
    # Check outputs
    assert 'local_logits' in outputs
    assert 'intermediate_logits' in outputs
    assert 'global_logits' in outputs
    assert 'combined_logits' in outputs
    
    # Check shapes
    assert outputs['local_logits'].shape == (batch_size, seq_len, 5)
    assert outputs['intermediate_logits'].shape == (batch_size, seq_len, 5)
    assert outputs['global_logits'].shape == (batch_size, seq_len, 5)
    assert outputs['combined_logits'].shape == (batch_size, seq_len, 5)


def test_model_masking():
    """Test model with masked inputs"""
    model = HierarchicalGenomeModel(
        vocab_size=5,
        embedding_dim=32,  # Smaller for testing
        num_local_layers=1,
        num_intermediate_layers=1,
        num_global_layers=1
    )
    
    # Create small batch of data
    batch_size = 2
    seq_len = 64
    input_ids = torch.randint(0, 5, (batch_size, seq_len))
    masked_input_ids = input_ids.clone()
    
    # Create masks and labels
    mask_token_id = 4  # N token
    attention_mask = torch.ones((batch_size, seq_len))
    labels = torch.full((batch_size, seq_len), -100)
    
    # Mask some tokens
    for i in range(batch_size):
        mask_positions = torch.randperm(seq_len)[:10]  # Mask 10 random positions
        for pos in mask_positions:
            masked_input_ids[i, pos] = mask_token_id
            labels[i, pos] = input_ids[i, pos]
    
    # Forward pass
    outputs = model(
        input_ids=input_ids,
        masked_input_ids=masked_input_ids,
        attention_mask=attention_mask,
        labels=labels
    )
    
    # Check outputs
    assert 'loss' in outputs
    assert outputs['loss'] is not None
    assert not torch.isnan(outputs['loss'])
    assert not torch.isinf(outputs['loss'])


def test_model_checkpoint():
    """Test saving and loading model checkpoint"""
    model = HierarchicalGenomeModel(
        vocab_size=5,
        embedding_dim=32  # Smaller for testing
    )
    
    # Set some parameter values to verify after loading
    with torch.no_grad():
        model.input_embedding.embedding.weight[0, 0] = 1.234
    
    # Save model to temporary file
    temp_dir = tempfile.mkdtemp()
    checkpoint_path = os.path.join(temp_dir, "model.pt")
    
    torch.save({
        'model_state_dict': model.state_dict(),
        'vocab_size': model.vocab_size,
        'embedding_dim': model.embedding_dim
    }, checkpoint_path)
    
    # Load model in a different instance
    loaded_model = HierarchicalGenomeModel.load_from_checkpoint(checkpoint_path)
    
    # Check parameters are loaded correctly
    assert loaded_model.vocab_size == model.vocab_size
    assert loaded_model.embedding_dim == model.embedding_dim
    assert torch.allclose(
        loaded_model.input_embedding.embedding.weight,
        model.input_embedding.embedding.weight
    )
    assert loaded_model.input_embedding.embedding.weight[0, 0].item() == 1.234
    
    # Clean up
    os.remove(checkpoint_path)
    os.rmdir(temp_dir)


def test_local_attention_block():
    """Test LocalAttentionBlock"""
    # Create block
    hidden_size = 32
    num_heads = 4
    block = LocalAttentionBlock(hidden_size=hidden_size, num_heads=num_heads)
    
    # Create input
    batch_size = 2
    seq_len = 16
    x = torch.randn(batch_size, seq_len, hidden_size)
    mask = torch.ones(batch_size, seq_len)
    
    # Forward pass
    output, attn_weights = block(x, mask)
    
    # Check output shape
    assert output.shape == (batch_size, seq_len, hidden_size)
    
    # Check attention weights
    assert attn_weights is not None


def test_global_attention_block():
    """Test GlobalAttentionBlock"""
    # Create block
    hidden_size = 32
    num_heads = 4
    block = GlobalAttentionBlock(hidden_size=hidden_size, num_heads=num_heads)
    
    # Create input
    batch_size = 2
    seq_len = 16
    x = torch.randn(batch_size, seq_len, hidden_size)
    
    # Forward pass
    output, attn_weights = block(x)
    
    # Check output shape
    assert output.shape == (batch_size, seq_len, hidden_size)
    
    # Check attention weights
    assert attn_weights is not None


def test_hierarchical_pooling():
    """Test HierarchicalPooling"""
    # Create pooling layer
    input_dim = 32
    pooling_factor = 2
    pooling = HierarchicalPooling(
        input_dim=input_dim,
        pooling_factor=pooling_factor,
        pooling_type="attention"
    )
    
    # Create input
    batch_size = 2
    seq_len = 16  # Must be divisible by pooling_factor
    x = torch.randn(batch_size, seq_len, input_dim)
    
    # Forward pass
    output = pooling(x)
    
    # Check output shape
    assert output.shape == (batch_size, seq_len // pooling_factor, input_dim)


def test_index_out_of_range_handling():
    """Test handling of out-of-range token indices"""
    # Create model with small vocab
    vocab_size = 5
    model = HierarchicalGenomeModel(vocab_size=vocab_size)
    
    # Create input with out-of-range tokens
    batch_size = 2
    seq_len = 16
    input_ids = torch.randint(0, 10, (batch_size, seq_len))  # Some tokens will be >= vocab_size
    attention_mask = torch.ones((batch_size, seq_len))
    
    # Forward pass should not raise an error
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    
    # Check outputs
    assert 'combined_logits' in outputs
    assert outputs['combined_logits'].shape == (batch_size, seq_len, vocab_size)


if __name__ == "__main__":
    # Run tests manually
    test_model_init()
    test_model_custom_params()
    test_model_forward()
    test_model_masking()
    test_model_checkpoint()
    test_local_attention_block()
    test_global_attention_block()
    test_hierarchical_pooling()
    test_index_out_of_range_handling()
    print("All tests passed!")
