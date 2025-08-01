#!/usr/bin/env python3
"""
Simplified Combined Model for Training Pipeline Testing

This is a simplified version of the combined HiGenLM-Bacformer model
that focuses on basic functionality for testing the training pipeline.
"""

import torch
import torch.nn as nn
import logging

from hglm.model.hierarchical import HierarchicalGenomeModel

logger = logging.getLogger(__name__)


class SimpleCombinedGenomeModel(nn.Module):
    """
    Simplified combined model that integrates HiGenLM with protein embeddings
    without requiring the full Bacformer implementation.
    """
    
    def __init__(
        self,
        vocab_size=5,  # A, C, G, T, N
        embedding_dim=256,
        protein_embedding_dim=480,  # ESM-2 dimension
        fusion_method='attention',
        dropout=0.1
    ):
        super().__init__()
        
        logger.info(f"Initializing SimpleCombinedGenomeModel with vocab_size={vocab_size}, embedding_dim={embedding_dim}")
        
        # Store configuration
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.protein_embedding_dim = protein_embedding_dim
        self.fusion_method = fusion_method
        
        # Initialize HiGenLM for genomic sequence processing
        self.higenlm = HierarchicalGenomeModel(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim
        )
        
        # Protein embedding processor
        self.protein_projection = nn.Linear(protein_embedding_dim, embedding_dim)
        
        # Fusion layer
        if fusion_method == 'attention':
            self.fusion_attention = nn.MultiheadAttention(
                embed_dim=embedding_dim,
                num_heads=8,
                dropout=dropout,
                batch_first=True
            )
        elif fusion_method == 'concat':
            self.fusion_layer = nn.Linear(embedding_dim * 2, embedding_dim)
        
        # Output projection for language modeling
        self.output_projection = nn.Linear(embedding_dim, vocab_size)
        
        logger.info(f"Model initialized with {sum(p.numel() for p in self.parameters()):,} parameters")
    
    def forward(
        self,
        genomic_sequence=None,
        input_ids=None,  # Alternative name for genomic_sequence
        protein_embeddings=None,
        attention_mask=None,
        return_dict=True
    ):
        """
        Forward pass of the combined model
        
        Args:
            genomic_sequence: Genomic sequence tokens [batch_size, seq_len]
            input_ids: Alternative name for genomic_sequence
            protein_embeddings: Protein embeddings [batch_size, num_proteins, protein_dim]
            attention_mask: Attention mask [batch_size, seq_len]
            return_dict: Whether to return a dictionary
            
        Returns:
            Dictionary with model outputs including logits
        """
        # Handle input parameter flexibility
        if genomic_sequence is None and input_ids is not None:
            genomic_sequence = input_ids
        elif genomic_sequence is None:
            raise ValueError("Either genomic_sequence or input_ids must be provided")
        
        batch_size, seq_len = genomic_sequence.shape
        
        # Process genomic sequence through HiGenLM
        try:
            higenlm_outputs = self.higenlm(
                input_ids=genomic_sequence,
                attention_mask=attention_mask
            )
            # Use the local representation as our main genomic representation
            genomic_repr = higenlm_outputs.get('local_representation', higenlm_outputs.get('last_hidden_state'))
            
        except Exception as e:
            logger.error(f"Error in HiGenLM forward pass: {e}")
            # Fallback: create simple embeddings
            genomic_repr = self.higenlm.input_embedding(genomic_sequence)
        
        # Process protein embeddings if provided
        if protein_embeddings is not None:
            # Project protein embeddings to genomic embedding dimension
            protein_repr = self.protein_projection(protein_embeddings)  # [batch, num_proteins, embedding_dim]
            
            # Fuse genomic and protein representations
            if self.fusion_method == 'attention':
                # Use attention to fuse protein information into genomic representation
                fused_repr, _ = self.fusion_attention(
                    query=genomic_repr,      # [batch, seq_len, embedding_dim]
                    key=protein_repr,        # [batch, num_proteins, embedding_dim]
                    value=protein_repr       # [batch, num_proteins, embedding_dim]
                )
            elif self.fusion_method == 'concat':
                # Average pool protein embeddings and concatenate
                protein_pooled = protein_repr.mean(dim=1, keepdim=True)  # [batch, 1, embedding_dim]
                protein_pooled = protein_pooled.expand(-1, seq_len, -1)  # [batch, seq_len, embedding_dim]
                
                # Concatenate and project
                concatenated = torch.cat([genomic_repr, protein_pooled], dim=-1)  # [batch, seq_len, 2*embedding_dim]
                fused_repr = self.fusion_layer(concatenated)  # [batch, seq_len, embedding_dim]
            else:
                # Simple addition
                protein_pooled = protein_repr.mean(dim=1, keepdim=True)  # [batch, 1, embedding_dim]
                protein_pooled = protein_pooled.expand(-1, seq_len, -1)  # [batch, seq_len, embedding_dim]
                fused_repr = genomic_repr + protein_pooled
        else:
            # No protein information, use only genomic representation
            fused_repr = genomic_repr
        
        # Generate output logits for language modeling
        logits = self.output_projection(fused_repr)  # [batch, seq_len, vocab_size]
        
        if return_dict:
            return {
                'logits': logits,
                'last_hidden_state': fused_repr,
                'genomic_representation': genomic_repr,
                'protein_representation': protein_embeddings,
                'higenlm_outputs': higenlm_outputs if 'higenlm_outputs' in locals() else None
            }
        else:
            return logits


def create_simple_combined_model(config):
    """
    Factory function to create a SimpleCombinedGenomeModel from config
    
    Args:
        config: Configuration object with model parameters
        
    Returns:
        SimpleCombinedGenomeModel instance
    """
    return SimpleCombinedGenomeModel(
        vocab_size=getattr(config, 'vocab_size', 5),
        embedding_dim=getattr(config, 'hidden_size', 256),
        protein_embedding_dim=getattr(config, 'protein_embedding_dim', 480),
        fusion_method=getattr(config, 'fusion_method', 'attention'),
        dropout=getattr(config, 'dropout', 0.1)
    )
