"""
Hierarchical genome language model architecture.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
import os

from hglm.model.attention import LocalAttentionBlock, GlobalAttentionBlock, BiologicalPriorModule
from hglm.model.pooling import HierarchicalPooling

logger = logging.getLogger(__name__)


class HDF5InputEmbedding(nn.Module):
    """
    Embedding layer that handles input_ids from HDF5 dataset
    with additional safety features to handle out-of-range indices.
    """
    def __init__(self, vocab_size=5, embedding_dim=256):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.vocab_size = vocab_size
        
    def forward(self, input_ids):
        """
        Convert input_ids to embeddings with safety checks
        
        Args:
            input_ids: Input token IDs of shape [batch_size, seq_len]
            
        Returns:
            embeddings: Token embeddings of shape [batch_size, seq_len, embedding_dim]
        """
        # Check for out-of-range indices
        if torch.max(input_ids).item() >= self.vocab_size:
            logger.warning(f"Found input_ids with value >= vocab_size ({self.vocab_size}).")
            logger.warning(f"Max input_id value: {torch.max(input_ids).item()}")
            logger.warning("Clipping values to prevent out-of-range error.")
            
            # Clip values to be within range
            input_ids = torch.clamp(input_ids, 0, self.vocab_size - 1)
            
        return self.embedding(input_ids)


class HierarchicalGenomeModel(nn.Module):
    """
    Main hierarchical genome language model that processes sequences at multiple levels.
    """
    def __init__(
        self,
        vocab_size=5,  # A, C, G, T, N (or mask)
        embedding_dim=256,
        local_window_size=512,
        num_local_layers=3,
        num_intermediate_layers=2,
        num_global_layers=2,
        intermediate_pooling_factor=4,
        global_pooling_factor=4,
        num_heads=8,
        dropout=0.1,
        use_biological_priors=True
    ):
        super().__init__()
        
        logger.info(f"Initializing model with vocab_size={vocab_size}, embedding_dim={embedding_dim}")
        
        # Save configuration
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.local_window_size = local_window_size
        self.use_biological_priors = use_biological_priors
        
        # Input embedding
        self.input_embedding = HDF5InputEmbedding(vocab_size, embedding_dim)
        
        # Local processing layers
        self.local_layers = nn.ModuleList([
            LocalAttentionBlock(hidden_size=embedding_dim, num_heads=num_heads, dropout=dropout)
            for _ in range(num_local_layers)
        ])
        
        # Intermediate hierarchical pooling
        self.intermediate_pooling = HierarchicalPooling(
            input_dim=embedding_dim,
            pooling_factor=intermediate_pooling_factor,
            pooling_type="attention"
        )
        
        # Intermediate processing layers
        self.intermediate_layers = nn.ModuleList([
            GlobalAttentionBlock(hidden_size=embedding_dim, num_heads=num_heads, dropout=dropout)
            for _ in range(num_intermediate_layers)
        ])
        
        # Global hierarchical pooling
        self.global_pooling = HierarchicalPooling(
            input_dim=embedding_dim,
            pooling_factor=global_pooling_factor,
            pooling_type="attention"
        )
        
        # Global processing layers
        self.global_layers = nn.ModuleList([
            GlobalAttentionBlock(hidden_size=embedding_dim, num_heads=num_heads, dropout=dropout)
            for _ in range(num_global_layers)
        ])
        
        # Biological prior module (optional)
        if use_biological_priors:
            self.biological_prior = BiologicalPriorModule(input_dim=embedding_dim)
        
        # Output layer (prediction head)
        self.output_layer = nn.Linear(embedding_dim, vocab_size)
        
    def forward(
        self, 
        input_ids=None, 
        masked_input_ids=None, 
        attention_mask=None, 
        labels=None
    ):
        """
        Forward pass with masking and proper attention mask handling
        
        Args:
            input_ids: Original input IDs (for teacher forcing or evaluation)
            masked_input_ids: Input IDs with masks applied (for training)
            attention_mask: Attention mask (1 for tokens, 0 for padding)
            labels: Target labels for masked tokens (-100 for non-masked)
            
        Returns:
            dict with losses and logits
        """
        # Use masked inputs if available, otherwise use original inputs
        if masked_input_ids is not None:
            x = masked_input_ids
        else:
            x = input_ids
        
        # Check for out-of-range indices
        if torch.max(x).item() >= self.vocab_size:
            logger.warning(f"Found input_ids with value >= vocab_size ({self.vocab_size}).")
            logger.warning(f"Max input_id value: {torch.max(x).item()}")
            logger.warning("Clipping values to prevent out-of-range error.")
            
            # Clip values to be within range
            x = torch.clamp(x, 0, self.vocab_size - 1)
        
        # Embed inputs
        embeddings = self.input_embedding(x)
        
        # Get dimensions
        batch_size, seq_len, dim = embeddings.shape
        
        # Process through local attention in chunks
        local_window_size = self.local_window_size
        
        local_outputs = []
        local_attn_maps = []
        for i in range(0, seq_len, local_window_size):
            end_idx = min(i + local_window_size, seq_len)
            local_x = embeddings[:, i:end_idx, :]
            
            # Create local attention mask if needed
            local_attn_mask = None
            if attention_mask is not None:
                local_attn_mask = attention_mask[:, i:end_idx]
                
                # Debug the attention mask
                if i == 0:  # Only print for first chunk
                    logger.debug(f"Attention mask shape: {local_attn_mask.shape}")
                    logger.debug(f"Attention mask dtype: {local_attn_mask.dtype}")
                    logger.debug(f"Attention mask values: {local_attn_mask[0][:10]}")  # First 10 values
            
            # Apply local attention layers
            local_attn_maps_layer = []
            for layer in self.local_layers:
                try:
                    local_x, attn_map = layer(local_x, local_attn_mask)
                    local_attn_maps_layer.append(attn_map)
                except Exception as e:
                    logger.error(f"Error in local attention: {e}")
                    logger.error(f"local_x shape: {local_x.shape}")
                    logger.error(f"local_attn_mask shape: {local_attn_mask.shape if local_attn_mask is not None else None}")
                    logger.error(f"local_attn_mask dtype: {local_attn_mask.dtype if local_attn_mask is not None else None}")
                    raise
                    
            local_outputs.append(local_x)
            local_attn_maps.append(local_attn_maps_layer)
            
        # Concatenate local outputs
        local_representation = torch.cat(local_outputs, dim=1)
        
        # Process through intermediate layers
        intermediate_representation = self.intermediate_pooling(local_representation)
        intermediate_attn_maps = []
        for layer in self.intermediate_layers:
            intermediate_representation, attn_map = layer(intermediate_representation)
            intermediate_attn_maps.append(attn_map)
            
        # Process through global layers
        global_representation = self.global_pooling(intermediate_representation)
        global_attn_maps = []
        for layer in self.global_layers:
            global_representation, attn_map = layer(global_representation)
            global_attn_maps.append(attn_map)
            
        # Apply biological priors if enabled
        if self.use_biological_priors:
            global_representation = self.biological_prior(global_representation)
            
        # Prepare representations for multi-level prediction
        
        # For local representation, we use it directly
        local_logits = self.output_layer(local_representation)
        
        # For intermediate and global representations, we upsample to match sequence length
        intermediate_logits = F.interpolate(
            self.output_layer(intermediate_representation).transpose(1, 2),
            size=seq_len,
            mode='linear'
        ).transpose(1, 2)
        
        global_logits = F.interpolate(
            self.output_layer(global_representation).transpose(1, 2),
            size=seq_len,
            mode='linear'
        ).transpose(1, 2)
        
        # Combine predictions with weighted average
        # The weights could be learned or fixed
        combined_logits = (
            0.6 * local_logits + 
            0.3 * intermediate_logits + 
            0.1 * global_logits
        )
        
        # Compute loss if labels are provided
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            
            # Check if labels are out of range
            valid_indices = (labels != -100)
            if valid_indices.sum() > 0:
                max_label = labels[valid_indices].max().item()
                if max_label >= self.output_layer.out_features:
                    logger.warning(f"Labels contain values >= vocab_size: {max_label}")
                    # Clip labels to be within range
                    labels = torch.clamp(labels, -100, self.output_layer.out_features - 1)
            
            # Compute loss on the combined logits
            loss = loss_fct(combined_logits.view(-1, self.output_layer.out_features), labels.view(-1))
            
            # Optionally compute losses at each level
            local_loss = loss_fct(local_logits.view(-1, self.output_layer.out_features), labels.view(-1))
            intermediate_loss = loss_fct(intermediate_logits.view(-1, self.output_layer.out_features), labels.view(-1))
            global_loss = loss_fct(global_logits.view(-1, self.output_layer.out_features), labels.view(-1))
            
        return {
            'loss': loss,
            'local_logits': local_logits,
            'intermediate_logits': intermediate_logits,
            'global_logits': global_logits,
            'combined_logits': combined_logits,
            'local_representation': local_representation,
            'intermediate_representation': intermediate_representation,
            'global_representation': global_representation,
            'local_attn_maps': local_attn_maps,
            'intermediate_attn_maps': intermediate_attn_maps,
            'global_attn_maps': global_attn_maps
        }
    
    def generate(self, seed_sequence, max_length=1000, temperature=1.0, nucleus_p=0.9):
        """
        Generate a new sequence from a seed sequence
        
        Args:
            seed_sequence: Initial sequence (list of token IDs)
            max_length: Maximum number of tokens to generate
            temperature: Sampling temperature (1.0 = normal, < 1.0 = more conservative)
            nucleus_p: Nucleus sampling probability threshold
            
        Returns:
            generated_sequence: List of token IDs
        """
        device = next(self.parameters()).device
        current_sequence = torch.tensor([seed_sequence], device=device)
        
        with torch.no_grad():
            for _ in range(max_length):
                # Create attention mask (all 1s)
                attention_mask = torch.ones_like(current_sequence)
                
                # Forward pass
                outputs = self.forward(input_ids=current_sequence, attention_mask=attention_mask)
                logits = outputs['combined_logits']
                
                # Get prediction for next token (last token in sequence)
                next_token_logits = logits[0, -1, :] / temperature
                
                # Apply nucleus sampling
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                
                # Remove tokens with cumulative probability above the threshold
                sorted_indices_to_remove = cumulative_probs > nucleus_p
                # Shift the indices to the right to keep the first token above threshold
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                # Set removed indices to large negative value
                indices_to_remove = sorted_indices[sorted_indices_to_remove]
                next_token_logits[indices_to_remove] = -float('Inf')
                
                # Sample from the filtered distribution
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, 1).unsqueeze(0)
                
                # Append to sequence
                current_sequence = torch.cat([current_sequence, next_token], dim=1)
                
        return current_sequence[0].tolist()
    
    @classmethod
    def load_from_checkpoint(cls, checkpoint_path, map_location=None):
        """
        Load model from checkpoint
        
        Args:
            checkpoint_path: Path to the checkpoint file
            map_location: Device to map model to
            
        Returns:
            model: Loaded model
        """
        if not os.path.exists(checkpoint_path):
            raise ValueError(f"Checkpoint file not found: {checkpoint_path}")
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=map_location)
        
        # Initialize model (with default parameters for now)
        model = cls()
        
        # Load state dict
        model.load_state_dict(checkpoint['model_state_dict'])
        
        logger.info(f"Model loaded from {checkpoint_path}")
        return model
