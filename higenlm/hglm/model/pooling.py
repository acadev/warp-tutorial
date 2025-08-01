"""
Hierarchical pooling mechanisms for genome language model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import logging

logger = logging.getLogger(__name__)


class HierarchicalPooling(nn.Module):
    """
    Pooling layer to create higher-level representations from lower-level ones.
    Implements multiple pooling strategies.
    """
    def __init__(self, input_dim, pooling_factor=4, pooling_type="attention"):
        """
        Initialize pooling layer
        
        Args:
            input_dim: Dimension of input features
            pooling_factor: Factor by which to reduce sequence length
            pooling_type: Type of pooling ("attention" or "conv")
        """
        super().__init__()
        self.pooling_factor = pooling_factor
        self.pooling_type = pooling_type
        self.input_dim = input_dim
        
        if pooling_type == "attention":
            # Attention-based pooling
            self.query = nn.Linear(input_dim, input_dim)
            self.key = nn.Linear(input_dim, input_dim)
            self.value = nn.Linear(input_dim, input_dim)
        elif pooling_type == "conv":
            # Convolutional pooling
            self.conv = nn.Conv1d(input_dim, input_dim, kernel_size=pooling_factor, stride=pooling_factor)
        elif pooling_type == "max":
            # Max pooling
            self.max_pool = nn.MaxPool1d(kernel_size=pooling_factor, stride=pooling_factor)
        else:
            raise ValueError(f"Unsupported pooling type: {pooling_type}")
        
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor of shape [batch_size, seq_len, input_dim]
            
        Returns:
            pooled: Pooled tensor of shape [batch_size, seq_len/pooling_factor, input_dim]
        """
        batch_size, seq_len, dim = x.shape
        
        if self.pooling_type == "attention":
            # Make sure sequence length is divisible by pooling factor
            padded_len = ((seq_len + self.pooling_factor - 1) // self.pooling_factor) * self.pooling_factor
            if padded_len != seq_len:
                padding = torch.zeros(batch_size, padded_len - seq_len, dim, device=x.device)
                x = torch.cat([x, padding], dim=1)
                seq_len = padded_len
            
            # Reshape to group tokens for pooling
            new_seq_len = seq_len // self.pooling_factor
            x = x.view(batch_size, new_seq_len, self.pooling_factor, dim)
            
            # Apply attention within each group
            # Project to queries, keys, values
            queries = self.query(x).transpose(1, 2)  # [B, pooling_factor, new_seq_len, dim]
            keys = self.key(x).transpose(1, 2)
            values = self.value(x).transpose(1, 2)
            
            # Compute attention scores and weights
            scores = torch.matmul(queries, keys.transpose(-1, -2)) / math.sqrt(dim)
            attn_weights = F.softmax(scores, dim=-1)
            
            # Apply attention weights to values
            pooled = torch.matmul(attn_weights, values)  # [B, pooling_factor, new_seq_len, dim]
            
            # Average over the pooling dimension
            pooled = pooled.mean(dim=1)  # [B, new_seq_len, dim]
            
        elif self.pooling_type == "conv":
            # Reshape for convolutional pooling
            x = x.transpose(1, 2)  # [B, dim, seq_len]
            pooled = self.conv(x)  # [B, dim, new_seq_len]
            pooled = pooled.transpose(1, 2)  # [B, new_seq_len, dim]
            
        elif self.pooling_type == "max":
            # Reshape for max pooling
            x = x.transpose(1, 2)  # [B, dim, seq_len]
            pooled = self.max_pool(x)  # [B, dim, new_seq_len]
            pooled = pooled.transpose(1, 2)  # [B, new_seq_len, dim]
            
        return pooled


class AdaptiveHierarchicalPooling(nn.Module):
    """
    Adaptive pooling that learns the optimal pooling factor for each level
    """
    def __init__(self, input_dim, max_pooling_factor=8, num_heads=4):
        """
        Initialize adaptive pooling
        
        Args:
            input_dim: Dimension of input features
            max_pooling_factor: Maximum pooling factor
            num_heads: Number of attention heads
        """
        super().__init__()
        self.input_dim = input_dim
        self.max_pooling_factor = max_pooling_factor
        self.num_heads = num_heads
        
        # Multi-head attention for adaptive pooling
        self.attention = nn.MultiheadAttention(input_dim, num_heads)
        
        # Projection layers
        self.query_proj = nn.Linear(input_dim, input_dim)
        self.key_proj = nn.Linear(input_dim, input_dim)
        self.value_proj = nn.Linear(input_dim, input_dim)
        
        # Learnable pooling factor (will be softmax-normalized)
        self.pooling_weights = nn.Parameter(torch.ones(max_pooling_factor))
        
    def forward(self, x):
        """
        Forward pass with adaptive pooling
        
        Args:
            x: Input tensor of shape [batch_size, seq_len, input_dim]
            
        Returns:
            pooled: Pooled tensor with adaptively determined sequence length
        """
        batch_size, seq_len, dim = x.shape
        
        # Normalize pooling weights
        pooling_probs = F.softmax(self.pooling_weights, dim=0)
        
        # Determine effective pooling factor (weighted average)
        effective_factor = torch.sum(pooling_probs * torch.arange(1, self.max_pooling_factor + 1, 
                                                                device=x.device))
        
        # Calculate target sequence length
        target_len = max(1, int(seq_len / effective_factor))
        
        # Project to queries, keys, values
        q = self.query_proj(x).transpose(0, 1)  # [seq_len, batch_size, dim]
        k = self.key_proj(x).transpose(0, 1)
        v = self.value_proj(x).transpose(0, 1)
        
        # Compute attention
        attn_output, _ = self.attention(q, k, v)
        attn_output = attn_output.transpose(0, 1)  # [batch_size, seq_len, dim]
        
        # Adaptive stride pooling
        indices = torch.linspace(0, seq_len - 1, target_len, device=x.device).long()
        pooled = attn_output[:, indices, :]
        
        return pooled
