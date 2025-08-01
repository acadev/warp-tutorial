"""
Attention mechanisms for hierarchical genome language model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)


class LocalAttentionBlock(nn.Module):
    """
    Local self-attention block for processing genome segments
    with proper attention mask handling.
    """
    def __init__(self, hidden_size=256, num_heads=8, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(hidden_size, num_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.ff = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Linear(hidden_size * 4, hidden_size),
            nn.Dropout(dropout)
        )
        
    def forward(self, x, mask=None):
        """
        Forward pass with proper attention mask handling
        
        Args:
            x: Input tensor of shape [batch_size, seq_len, hidden_size]
            mask: Attention mask of shape [batch_size, seq_len]
            
        Returns:
            x: Processed tensor of shape [batch_size, seq_len, hidden_size]
            attn_weights: Attention weights
        """
        # For MultiheadAttention, we need to transpose the input
        # from [batch_size, seq_len, hidden_size] to [seq_len, batch_size, hidden_size]
        x_transposed = x.transpose(0, 1)
        
        # Handle the attention mask properly
        # PyTorch's MultiheadAttention accepts two kinds of masks:
        # 1. attn_mask: [seq_len, seq_len] or [batch_size, num_heads, seq_len, seq_len]
        # 2. key_padding_mask: [batch_size, seq_len] where True means to mask
        key_padding_mask = None
        if mask is not None:
            # Convert integer mask (1 = keep, 0 = mask) to boolean mask (False = keep, True = mask)
            # Note: PyTorch's MultiheadAttention expects True where we WANT to mask
            key_padding_mask = (mask == 0).bool()
        
        # Self-attention with residual connection
        attn_out, attn_weights = self.attention(
            x_transposed, x_transposed, x_transposed,
            key_padding_mask=key_padding_mask, 
            need_weights=True
        )
        
        # Transpose back to [batch_size, seq_len, hidden_size]
        attn_out = attn_out.transpose(0, 1)
        
        # Apply normalization and residual connection
        x = self.norm1(x + attn_out)
        
        # Feed-forward with residual connection
        ff_out = self.ff(x)
        x = self.norm2(x + ff_out)
        
        return x, attn_weights


class GlobalAttentionBlock(nn.Module):
    """
    Global attention block for long-range genomic interactions
    with fixed attention mask handling.
    """
    def __init__(self, hidden_size=256, num_heads=8, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(hidden_size, num_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.ff = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Linear(hidden_size * 4, hidden_size),
            nn.Dropout(dropout)
        )
        
    def forward(self, x):
        """
        Forward pass for global attention with proper tensor transposition
        
        Args:
            x: Input tensor of shape [batch_size, seq_len, hidden_size]
            
        Returns:
            x: Processed tensor of shape [batch_size, seq_len, hidden_size]
            attn_weights: Attention weights
        """
        # For MultiheadAttention, we need to transpose the input
        # from [batch_size, seq_len, hidden_size] to [seq_len, batch_size, hidden_size]
        x_transposed = x.transpose(0, 1)
        
        # Global self-attention with residual connection
        attn_out, attn_weights = self.attention(
            x_transposed, x_transposed, x_transposed, 
            need_weights=True
        )
        
        # Transpose back to [batch_size, seq_len, hidden_size]
        attn_out = attn_out.transpose(0, 1)
        
        # Apply normalization and residual connection
        x = self.norm1(x + attn_out)
        
        # Feed-forward with residual connection
        ff_out = self.ff(x)
        x = self.norm2(x + ff_out)
        
        return x, attn_weights


class BiologicalPriorModule(nn.Module):
    """
    Module that incorporates biological priors inspired by Evo2
    """
    def __init__(self, input_dim, num_priors=5):
        super().__init__()
        self.prior_embeddings = nn.Parameter(torch.randn(num_priors, input_dim))
        self.attention = nn.MultiheadAttention(input_dim, 1)
        
    def forward(self, x):
        """
        Apply biological priors to the input
        
        Args:
            x: Input tensor of shape [batch_size, seq_len, hidden_size]
            
        Returns:
            x: Modulated tensor of shape [batch_size, seq_len, hidden_size]
        """
        batch_size, seq_len, dim = x.shape
        
        # Expand prior embeddings for batch dimension
        priors = self.prior_embeddings.unsqueeze(0).expand(batch_size, -1, -1)
        
        # Transpose for MultiheadAttention
        priors_transposed = priors.transpose(0, 1)
        x_transposed = x.transpose(0, 1)
        
        # Use priors as queries to attend to the sequence
        prior_context, _ = self.attention(priors_transposed, x_transposed, x_transposed)
        
        # Transpose back
        prior_context = prior_context.transpose(0, 1)
        
        # Use the prior context to modulate the sequence representation
        context_expanded = prior_context.mean(dim=1, keepdim=True).expand_as(x)
        x = x + 0.1 * context_expanded  # Soft modulation
        
        return x
