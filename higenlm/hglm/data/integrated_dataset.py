#!/usr/bin/env python3
"""
Integrated Dataset for HiGenLM-Bacformer Training

This dataset class works with the HDF5 structure created by BacformerDatasetCreator
and provides data in the format expected by the integrated model.
"""

import os
import random
import logging
import torch
import numpy as np
import h5py
from torch.utils.data import Dataset
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class IntegratedGenomeDataset(Dataset):
    """
    Dataset for training the integrated HiGenLM-Bacformer model.
    
    Expected HDF5 structure from BacformerDatasetCreator:
    - genomes/
      - genome_0/
        - genomic_sequence: integer-encoded nucleotide sequence  
        - protein_sequences: protein sequences as strings
        - protein_positions: positions of proteins in genome
        - gene_names: names of genes
      - genome_1/
        ...
    """
    
    def __init__(
        self,
        hdf5_path: str,
        split: str = 'train',
        split_ratio: Dict[str, float] = {'train': 0.8, 'val': 0.1, 'test': 0.1},
        max_genomic_length: int = 50000,
        max_proteins: int = 1000,
        protein_embedding_dim: int = 480,
        random_seed: int = 42
    ):
        """
        Initialize the integrated dataset
        
        Args:
            hdf5_path: Path to the HDF5 file created by BacformerDatasetCreator
            split: Which split to use ('train', 'val', or 'test')
            split_ratio: Ratio for splitting the data
            max_genomic_length: Maximum length for genomic sequences
            max_proteins: Maximum number of proteins per genome
            protein_embedding_dim: Dimension of protein embeddings
            random_seed: Random seed for reproducibility
        """
        self.hdf5_path = hdf5_path
        self.split = split
        self.split_ratio = split_ratio
        self.max_genomic_length = max_genomic_length
        self.max_proteins = max_proteins
        self.protein_embedding_dim = protein_embedding_dim
        
        # Set random seed
        random.seed(random_seed)
        np.random.seed(random_seed)
        
        # Load genome information and create split indices
        self._load_genome_info()
        self.indices = self._create_split_indices()
        
        logger.info(f"Loaded {len(self.indices)} genomes for {split} split")
    
    def _load_genome_info(self):
        """Load genome information from HDF5 file"""
        with h5py.File(self.hdf5_path, 'r') as f:
            genomes_group = f['genomes']
            self.genome_keys = list(genomes_group.keys())
            self.total_genomes = len(self.genome_keys)
            
            logger.info(f"Found {self.total_genomes} genomes in dataset")
            
            # Log structure of first genome for debugging
            if self.genome_keys:
                first_genome = genomes_group[self.genome_keys[0]]
                logger.info(f"First genome structure: {list(first_genome.keys())}")
                for key in first_genome.keys():
                    if hasattr(first_genome[key], 'shape'):
                        logger.info(f"  {key}: shape {first_genome[key].shape}")
                    else:
                        logger.info(f"  {key}: {type(first_genome[key])}")
    
    def _create_split_indices(self):
        """Create indices for the specified split"""
        # Generate random permutation of indices
        all_indices = np.random.permutation(self.total_genomes)
        
        # Calculate split boundaries
        train_end = int(self.total_genomes * self.split_ratio['train'])
        val_end = train_end + int(self.total_genomes * self.split_ratio['val'])
        
        # Get indices for the specified split
        if self.split == 'train':
            return all_indices[:train_end]
        elif self.split == 'val':
            return all_indices[train_end:val_end]
        elif self.split == 'test':
            return all_indices[val_end:]
        else:
            raise ValueError(f"Invalid split: {self.split}")
    
    def __len__(self):
        return len(self.indices)
    
    def _encode_nucleotide_sequence(self, sequence: str) -> torch.Tensor:
        """Convert string nucleotide sequence to integer tensor"""
        encoding = {'A': 1, 'C': 2, 'G': 3, 'T': 4, 'N': 0}  # 0 for padding/unknown
        
        encoded = []
        for nucleotide in sequence.upper():
            encoded.append(encoding.get(nucleotide, 0))
        
        return torch.tensor(encoded, dtype=torch.long)
    
    def _decode_nucleotide_sequence(self, encoded_seq) -> str:
        """Convert integer-encoded sequence back to string"""
        decoding = {0: 'N', 1: 'A', 2: 'C', 3: 'G', 4: 'T'}
        return ''.join([decoding.get(int(code), 'N') for code in encoded_seq])
    
    def _generate_protein_embeddings(self, protein_sequences: List[str]) -> torch.Tensor:
        """
        Generate dummy protein embeddings for protein sequences.
        In a real implementation, this would use ESM-2 embeddings.
        """
        num_proteins = min(len(protein_sequences), self.max_proteins)
        embeddings = torch.randn(num_proteins, self.protein_embedding_dim)
        
        # Pad to max_proteins if needed
        if num_proteins < self.max_proteins:
            padding = torch.zeros(self.max_proteins - num_proteins, self.protein_embedding_dim)
            embeddings = torch.cat([embeddings, padding], dim=0)
        
        return embeddings
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single genome sample"""
        genome_idx = self.indices[idx]
        genome_key = self.genome_keys[genome_idx]
        
        with h5py.File(self.hdf5_path, 'r') as f:
            genome_group = f['genomes'][genome_key]
            
            # Get genomic sequence
            encoded_genomic_seq = genome_group['genomic_sequence'][:]
            genomic_sequence_str = self._decode_nucleotide_sequence(encoded_genomic_seq)
            
            # Truncate genomic sequence if too long
            if len(genomic_sequence_str) > self.max_genomic_length:
                genomic_sequence_str = genomic_sequence_str[:self.max_genomic_length]
            
            # Convert to tensor
            genomic_sequence = self._encode_nucleotide_sequence(genomic_sequence_str)
            
            # Get protein sequences
            protein_sequences = [seq.decode('utf-8') if isinstance(seq, bytes) else str(seq) 
                               for seq in genome_group['protein_sequences'][:]]
            
            # Limit number of proteins
            protein_sequences = protein_sequences[:self.max_proteins]
            
            # Generate protein embeddings (dummy for now)
            protein_embeddings = self._generate_protein_embeddings(protein_sequences)
            
            # Create attention mask for genomic sequence
            attention_mask = torch.ones(len(genomic_sequence), dtype=torch.long)
            
            return {
                'genomic_sequence': genomic_sequence,
                'protein_embeddings': protein_embeddings,
                'attention_mask': attention_mask,
                'num_proteins': torch.tensor(len(protein_sequences), dtype=torch.long)
            }


def collate_integrated_batch(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Collate function for integrated model batches
    """
    batch_size = len(batch)
    
    # Get maximum lengths
    max_genomic_len = max(item['genomic_sequence'].shape[0] for item in batch)
    max_proteins = max(item['protein_embeddings'].shape[0] for item in batch)
    protein_dim = batch[0]['protein_embeddings'].shape[1]
    
    # Initialize padded tensors
    genomic_sequences = torch.zeros(batch_size, max_genomic_len, dtype=torch.long)
    protein_embeddings = torch.zeros(batch_size, max_proteins, protein_dim)
    attention_masks = torch.zeros(batch_size, max_genomic_len, dtype=torch.long)
    num_proteins = torch.zeros(batch_size, dtype=torch.long)
    
    # Fill in the data
    for i, item in enumerate(batch):
        seq_len = item['genomic_sequence'].shape[0]
        num_prots = item['protein_embeddings'].shape[0]
        
        genomic_sequences[i, :seq_len] = item['genomic_sequence']
        protein_embeddings[i, :num_prots] = item['protein_embeddings']
        attention_masks[i, :seq_len] = item['attention_mask']
        num_proteins[i] = item['num_proteins']
    
    return {
        'genomic_sequence': genomic_sequences,
        'protein_embeddings': protein_embeddings,
        'attention_mask': attention_masks,
        'num_proteins': num_proteins
    }
