"""
Visualization utilities for hierarchical genome language model.
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import logging
import h5py
from hglm.data.dataset import GenomicHDF5Dataset

logger = logging.getLogger(__name__)


def visualize_attention(model, hdf5_path, sample_idx=0, output_dir=None):
    """
    Visualize attention patterns across hierarchy levels
    
    Args:
        model: Trained hierarchical model
        hdf5_path: Path to HDF5 file
        sample_idx: Index of sample to visualize
        output_dir: Directory to save visualizations (defaults to 'attention_maps')
    
    Returns:
        output_files: List of paths to generated visualization files
    """
    if output_dir is None:
        output_dir = 'attention_maps'
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    # Ensure model is in evaluation mode
    model.eval()
    device = next(model.parameters()).device
    
    # Load dataset and get sample
    dataset = GenomicHDF5Dataset(
        hdf5_path=hdf5_path,
        split='val',
        use_hierarchical_masking=False  # Just want to visualize attention
    )
    
    sample = dataset[sample_idx]
    
    # Move tensors to device
    input_ids = sample['input_ids'].unsqueeze(0).to(device)
    attention_mask = sample['attention_mask'].unsqueeze(0).to(device)
    
    # Get sequence info
    sequence_id = sample['id']
    sequence = sample.get('sequence', None)
    
    logger.info(f"Visualizing attention for sequence {sequence_id}")
    
    output_files = []
    
    with torch.no_grad():
        # Forward pass
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Extract attention maps
        local_attn_maps = outputs.get('local_attn_maps', [])
        intermediate_attn_maps = outputs.get('intermediate_attn_maps', [])
        global_attn_maps = outputs.get('global_attn_maps', [])
        
        # Get representations
        local_repr = outputs['local_representation']
        intermediate_repr = outputs['intermediate_representation']
        global_repr = outputs['global_representation']
        
        # Visualize local attention
        if local_attn_maps and len(local_attn_maps) > 0:
            # For first window of first layer
            if len(local_attn_maps[0]) > 0 and len(local_attn_maps[0][0]) > 0:
                attn_map = local_attn_maps[0][0][0].cpu()  # First window, first layer
                
                # Average over heads if needed
                if attn_map.dim() > 2:
                    attn_map = attn_map.mean(dim=0)
                
                # Plot heatmap
                plt.figure(figsize=(10, 8))
                plt.imshow(attn_map[:100, :100].numpy(), cmap='viridis')
                plt.colorbar()
                plt.title(f'Local Attention - Layer 1')
                plt.xlabel('Position (Key)')
                plt.ylabel('Position (Query)')
                
                # Save figure
                output_path = os.path.join(output_dir, f'local_attention_{sequence_id}.png')
                plt.savefig(output_path)
                plt.close()
                output_files.append(output_path)
        
        # Visualize intermediate attention
        if intermediate_attn_maps and len(intermediate_attn_maps) > 0:
            attn_map = intermediate_attn_maps[0][0].cpu()  # First layer
            
            # Average over heads if needed
            if attn_map.dim() > 2:
                attn_map = attn_map.mean(dim=0)
            
            # Plot heatmap
            plt.figure(figsize=(10, 8))
            plt.imshow(attn_map.numpy(), cmap='viridis')
            plt.colorbar()
            plt.title(f'Intermediate Attention - Layer 1')
            plt.xlabel('Position (Key)')
            plt.ylabel('Position (Query)')
            
            # Save figure
            output_path = os.path.join(output_dir, f'intermediate_attention_{sequence_id}.png')
            plt.savefig(output_path)
            plt.close()
            output_files.append(output_path)
        
        # Visualize global attention
        if global_attn_maps and len(global_attn_maps) > 0:
            attn_map = global_attn_maps[0][0].cpu()  # First layer
            
            # Average over heads if needed
            if attn_map.dim() > 2:
                attn_map = attn_map.mean(dim=0)
            
            # Plot heatmap
            plt.figure(figsize=(10, 8))
            plt.imshow(attn_map.numpy(), cmap='viridis')
            plt.colorbar()
            plt.title(f'Global Attention - Layer 1')
            plt.xlabel('Position (Key)')
            plt.ylabel('Position (Query)')
            
            # Save figure
            output_path = os.path.join(output_dir, f'global_attention_{sequence_id}.png')
            plt.savefig(output_path)
            plt.close()
            output_files.append(output_path)
        
        # Visualize representation similarity across hierarchy levels
        # Convert to numpy for correlation calculation
        local_flat = local_repr[0].cpu().numpy()
        inter_flat = F.interpolate(
            intermediate_repr.transpose(1, 2), 
            size=local_repr.shape[1]
        ).transpose(1, 2)[0].cpu().numpy()
        global_flat = F.interpolate(
            global_repr.transpose(1, 2), 
            size=local_repr.shape[1]
        ).transpose(1, 2)[0].cpu().numpy()
        
        # Calculate correlations
        corr_local_inter = np.corrcoef(
            local_flat.reshape(-1), 
            inter_flat.reshape(-1)
        )[0, 1]
        
        corr_local_global = np.corrcoef(
            local_flat.reshape(-1), 
            global_flat.reshape(-1)
        )[0, 1]
        
        corr_inter_global = np.corrcoef(
            inter_flat.reshape(-1), 
            global_flat.reshape(-1)
        )[0, 1]
        
        # Plot correlation matrix
        plt.figure(figsize=(8, 6))
        corr_matrix = np.array([
            [1.0, corr_local_inter, corr_local_global],
            [corr_local_inter, 1.0, corr_inter_global],
            [corr_local_global, corr_inter_global, 1.0]
        ])
        
        plt.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
        plt.colorbar()
        
        # Add labels
        labels = ['Local', 'Intermediate', 'Global']
        plt.xticks(np.arange(len(labels)), labels)
        plt.yticks(np.arange(len(labels)), labels)
        
        # Add correlation values as text
        for i in range(3):
            for j in range(3):
                plt.text(j, i, f'{corr_matrix[i, j]:.2f}', 
                        ha='center', va='center', color='black')
        
        plt.title('Correlation between Hierarchical Representations')
        
        # Save figure
        output_path = os.path.join(output_dir, f'hierarchy_correlation_{sequence_id}.png')
        plt.savefig(output_path)
        plt.close()
        output_files.append(output_path)
        
        # Visualize masked positions and predictions if available
        if 'masked_input_ids' in sample:
            masked_input_ids = sample['masked_input_ids'].unsqueeze(0).to(device)
            
            # Get predictions
            outputs_masked = model(
                masked_input_ids=masked_input_ids,
                attention_mask=attention_mask
            )
            
            logits = outputs_masked['combined_logits']
            preds = torch.argmax(logits, dim=-1)
            
            # Find masked positions
            mask_token_id = 4  # Assuming 4 is mask token
            mask_positions = (masked_input_ids[0] == mask_token_id).nonzero(as_tuple=True)[0]
            
            if len(mask_positions) > 0:
                # Convert to nucleotides
                nucleotides = ['A', 'C', 'G', 'T', 'N']
                
                # Show a segment with masks
                first_mask = mask_positions[0]
                window_start = max(0, first_mask - 10)
                window_end = min(len(masked_input_ids[0]), first_mask + 30)
                
                # Get sequences
                masked_seq = ''.join([nucleotides[i] if i < len(nucleotides) else '?' 
                                     for i in masked_input_ids[0][window_start:window_end].cpu().numpy()])
                orig_seq = ''.join([nucleotides[i] if i < len(nucleotides) else '?' 
                                   for i in input_ids[0][window_start:window_end].cpu().numpy()])
                pred_seq = ''.join([nucleotides[i] if i < len(nucleotides) else '?'
                                   for i in preds[0][window_start:window_end].cpu().numpy()])
                
                # Create visualization
                plt.figure(figsize=(12, 6))
                
                plt.subplot(3, 1, 1)
                plt.text(0, 0.5, f"Masked: {masked_seq}")
                plt.axis('off')
                plt.title('Masked Sequence')
                
                plt.subplot(3, 1, 2)
                plt.text(0, 0.5, f"Original: {orig_seq}")
                plt.axis('off')
                plt.title('Original Sequence')
                
                plt.subplot(3, 1, 3)
                plt.text(0, 0.5, f"Predicted: {pred_seq}")
                plt.axis('off')
                plt.title('Predicted Sequence')
                
                plt.tight_layout()
                
                # Save figure
                output_path = os.path.join(output_dir, f'masked_prediction_{sequence_id}.png')
                plt.savefig(output_path)
                plt.close()
                output_files.append(output_path)
        
    return output_files


def visualize_genome_coverage(model, hdf5_path, output_dir=None):
    """
    Visualize how well the model can cover entire genomes
    
    Args:
        model: Trained hierarchical model
        hdf5_path: Path to HDF5 file
        output_dir: Directory to save visualizations
        
    Returns:
        output_files: List of paths to generated visualization files
    """
    if output_dir is None:
        output_dir = 'genome_coverage'
        
    os.makedirs(output_dir, exist_ok=True)
    
    # Load genomic data
    with h5py.File(hdf5_path, 'r') as h5_file:
        # Get genome sizes if available
        genome_lengths = []
        if 'sequence' in h5_file:
            for i in range(min(100, len(h5_file['sequence']))):
                seq = h5_file['sequence'][i]
                if isinstance(seq, bytes):
                    seq = seq.decode('utf-8')
                genome_lengths.append(len(seq))
        else:
            # Estimate from input_ids and attention_mask
            for i in range(min(100, len(h5_file['attention_mask']))):
                mask = h5_file['attention_mask'][i]
                genome_lengths.append(np.sum(mask))
    
    # Plot genome length distribution
    plt.figure(figsize=(10, 6))
    plt.hist(genome_lengths, bins=20)
    plt.title('Genome Length Distribution')
    plt.xlabel('Genome Length (bp)')
    plt.ylabel('Count')
    
    # Mark model's context window
    local_window = model.local_window_size
    plt.axvline(x=local_window, color='r', linestyle='--', 
                label=f'Local Window ({local_window} bp)')
    
    # Calculate intermediate context
    intermediate_window = local_window * 4  # Assuming pooling factor of 4
    plt.axvline(x=intermediate_window, color='g', linestyle='--', 
                label=f'Intermediate Context (~{intermediate_window} bp)')
    
    # Calculate global context
    global_window = intermediate_window * 4  # Assuming pooling factor of 4
    plt.axvline(x=global_window, color='b', linestyle='--', 
                label=f'Global Context (~{global_window} bp)')
    
    plt.legend()
    
    # Save figure
    output_path = os.path.join(output_dir, 'genome_coverage.png')
    plt.savefig(output_path)
    plt.close()
    
    return [output_path]


def visualize_embedding_pca(model, hdf5_path, n_samples=1000, output_dir=None):
    """
    Visualize PCA of token embeddings
    
    Args:
        model: Trained hierarchical model
        hdf5_path: Path to HDF5 file
        n_samples: Number of samples to use
        output_dir: Directory to save visualizations
        
    Returns:
        output_files: List of paths to generated visualization files
    """
    from sklearn.decomposition import PCA
    
    if output_dir is None:
        output_dir = 'embedding_pca'
        
    os.makedirs(output_dir, exist_ok=True)
    
    # Get embedding weights
    embedding_weights = model.input_embedding.embedding.weight.detach().cpu().numpy()
    
    # Apply PCA
    pca = PCA(n_components=2)
    embedding_pca = pca.fit_transform(embedding_weights)
    
    # Plot PCA
    plt.figure(figsize=(10, 8))
    plt.scatter(embedding_pca[:, 0], embedding_pca[:, 1], alpha=0.7)
    
    # Annotate key nucleotides
    nucleotides = ['A', 'C', 'G', 'T', 'N']
    for i, nuc in enumerate(nucleotides):
        if i < len(embedding_pca):
            plt.annotate(nuc, (embedding_pca[i, 0], embedding_pca[i, 1]), fontsize=12)
    
    plt.title('PCA of Token Embeddings')
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
    
    # Save figure
    output_path = os.path.join(output_dir, 'embedding_pca.png')
    plt.savefig(output_path)
    plt.close()
    
    return [output_path]
