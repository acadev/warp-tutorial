import os
import random
import logging
import torch
import numpy as np
import h5py
from torch.utils.data import Dataset, DataLoader

from bacformer.pp import protein_seqs_to_bacformer_inputs
from hglm.data.dataset import GenomicHDF5Dataset
from hglm.data.bvbrc_acquisition import BVBRCDataAcquisition

logger = logging.getLogger(__name__)


class CombinedGenomeDataset(GenomicHDF5Dataset):
    """
    Enhanced dataset that combines HiGenLM's HDF5 data with Bacformer's protein embeddings.
    """

    def __init__(
        self,
        hdf5_path,
        split='train',
        split_ratio={'train': 0.8, 'val': 0.1, 'test': 0.1},
        mask_prob=0.15,
        mask_token_id=4,  # Typically N in DNA
        random_seed=42,
        max_length=10240,
        use_hierarchical_masking=True,
        protein_data_path=None  # Path to protein sequence data if available
    ):
        super().__init__(
            hdf5_path=hdf5_path,
            split=split,
            split_ratio=split_ratio,
            mask_prob=mask_prob,
            mask_token_id=mask_token_id,
            random_seed=random_seed,
            max_length=max_length,
            use_hierarchical_masking=use_hierarchical_masking
        )
        
        self.protein_data_path = protein_data_path
        
        # Check if protein data is available
        if protein_data_path and os.path.exists(protein_data_path):
            with h5py.File(protein_data_path, 'r') as h5_file:
                self.has_protein_sequences = 'protein_sequences' in h5_file
                logger.info(f"Protein data found: {list(h5_file.keys())}")
        else:
            self.has_protein_sequences = False
            logger.warning("No protein data available. Using dummy embeddings.")

    def _generate_dummy_protein_embeddings(self, seq_len, embedding_dim=480):
        """
        Generate dummy protein embeddings for testing when real data is not available.
        """
        # Assuming ~300 amino acids per 1000 nucleotides (typical gene density)
        num_proteins = max(1, seq_len // 300)
        protein_embeddings = torch.randn(num_proteins, embedding_dim)
        
        # Pad or truncate to match sequence length expectation
        if num_proteins < seq_len:
            # Repeat embeddings to match sequence length
            repeat_factor = seq_len // num_proteins + 1
            protein_embeddings = protein_embeddings.repeat(repeat_factor, 1)[:seq_len]
        elif num_proteins > seq_len:
            protein_embeddings = protein_embeddings[:seq_len]
            
        return protein_embeddings

    def __getitem__(self, idx):
        """
        Get a single item from the combined dataset
        """
        # Get original data from parent class
        base_data = super().__getitem__(idx)
        
        # Get sequence length
        seq_len = base_data['attention_mask'].sum().item()
        
        # Get protein embeddings
        try:
            if self.has_protein_sequences:
                # Get the actual index in the HDF5 file
                h5_idx = self.indices[idx]
                
                with h5py.File(self.protein_data_path, 'r') as h5_file:
                    protein_sequences = h5_file['protein_sequences'][h5_idx]
                    if isinstance(protein_sequences, bytes):
                        protein_sequences = protein_sequences.decode('utf-8')
                    
                    # Convert protein sequences to embeddings using Bacformer's preprocessing
                    try:
                        protein_inputs = protein_seqs_to_bacformer_inputs(
                            protein_sequences.split(','),  # Assume comma-separated sequences
                            device='cpu',
                            batch_size=32,
                            max_n_proteins=6000
                        )
                        protein_embeddings = protein_inputs['protein_embeddings'][0]  # Get first batch item
                    except Exception as e:
                        logger.warning(f"Error processing protein sequences: {e}. Using dummy embeddings.")
                        protein_embeddings = self._generate_dummy_protein_embeddings(seq_len)
            else:
                # Generate dummy protein embeddings
                protein_embeddings = self._generate_dummy_protein_embeddings(seq_len)
            
            # Ensure protein embeddings match sequence length
            if protein_embeddings.shape[0] != seq_len:
                if protein_embeddings.shape[0] < seq_len:
                    # Pad with zeros
                    padding = torch.zeros(seq_len - protein_embeddings.shape[0], protein_embeddings.shape[1])
                    protein_embeddings = torch.cat([protein_embeddings, padding], dim=0)
                else:
                    # Truncate
                    protein_embeddings = protein_embeddings[:seq_len]
            
        except Exception as e:
            logger.error(f"Failed to get protein embeddings: {e}. Assigning zero embeddings.")
            protein_embeddings = torch.zeros(seq_len, 480)  # Default embedding dimension
        
        # Add protein embeddings to the data
        base_data['protein_embeddings'] = protein_embeddings
        
        # Filter out None values that can cause collation issues
        filtered_data = {}
        for key, value in base_data.items():
            if value is not None:
                filtered_data[key] = value
        
        return filtered_data


def create_combined_data_loaders(
    hdf5_path,
    protein_data_path=None,
    batch_size=8,
    num_workers=0,
    use_hierarchical_masking=True,
    random_seed=42
):
    """
    Create data loaders for the combined training
    
    Args:
        hdf5_path: Path to the HDF5 file with genomic data
        protein_data_path: Path to the HDF5 file with protein sequences (optional)
        batch_size: Batch size for the data loaders
        num_workers: Number of workers for parallel data loading
        use_hierarchical_masking: Whether to use hierarchical masking
        random_seed: Random seed for reproducibility
        
    Returns:
        train_dataloader: DataLoader for training data
        val_dataloader: DataLoader for validation data
        max_token_id: Maximum token ID in the dataset
    """
    # Create datasets
    train_dataset = CombinedGenomeDataset(
        hdf5_path=hdf5_path,
        protein_data_path=protein_data_path,
        split='train',
        use_hierarchical_masking=use_hierarchical_masking,
        random_seed=random_seed
    )
    
    val_dataset = CombinedGenomeDataset(
        hdf5_path=hdf5_path,
        protein_data_path=protein_data_path,
        split='val',
        use_hierarchical_masking=use_hierarchical_masking,
        random_seed=random_seed
    )
    
    # Create data loaders
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_dataloader, val_dataloader, train_dataset.max_token_id
