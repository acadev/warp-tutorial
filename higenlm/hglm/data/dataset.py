"""
HDF5-based dataset for bacterial genome data.
"""

import os
import random
import logging
import torch
import numpy as np
import h5py
from torch.utils.data import Dataset, DataLoader

logger = logging.getLogger(__name__)


class GenomicHDF5Dataset(Dataset):
    """
    Dataset for accessing bacterial genome data stored in HDF5 format
    that properly handles multiprocessing by not storing h5py File objects.
    
    Expected HDF5 structure:
    - attention_mask: Dataset {N, M} - 1 for tokens, 0 for padding
    - description: Dataset {N} - Optional descriptions
    - id: Dataset {N} - Sequence identifiers
    - input_ids: Dataset {N, M} - Token IDs
    - sequence: Dataset {N} - Optional original sequences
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
        use_hierarchical_masking=True
    ):
        """
        Initialize the dataset
        
        Args:
            hdf5_path: Path to the HDF5 file
            split: Which split to use ('train', 'val', or 'test')
            split_ratio: Ratio for splitting the data
            mask_prob: Probability of masking a token
            mask_token_id: Token ID to use for masking
            random_seed: Random seed for reproducibility
            max_length: Maximum sequence length
            use_hierarchical_masking: Whether to use hierarchical masking
        """
        self.hdf5_path = hdf5_path
        self.split = split
        self.split_ratio = split_ratio
        self.mask_prob = mask_prob
        self.mask_token_id = mask_token_id
        self.max_length = max_length
        self.use_hierarchical_masking = use_hierarchical_masking
        
        # Set random seed
        random.seed(random_seed)
        np.random.seed(random_seed)
        
        # Get total number of sequences and create split indices
        # We do this once at initialization to avoid reopening the file repeatedly
        with h5py.File(hdf5_path, 'r') as h5_file:
            self.total_sequences = len(h5_file['id'])
            
            # Determine the max token ID in the dataset to properly size embeddings
            try:
                # Sample a few sequences to check token range
                sample_indices = random.sample(range(self.total_sequences), 
                                            min(1000, self.total_sequences))
                sample_data = h5_file['input_ids'][sample_indices]
                self.max_token_id = int(np.max(sample_data))
                logger.info(f"Detected max token ID: {self.max_token_id}")
            except Exception as e:
                logger.warning(f"Could not determine max token ID: {e}")
                self.max_token_id = 100  # Default high value to be safe
            
            # Create split indices
            self.indices = self._create_split_indices()
            
            # Store some metadata about dataset structure
            self.has_description = 'description' in h5_file
            self.has_sequence = 'sequence' in h5_file
            
            # Log dataset info
            logger.info(f"HDF5 file structure: {list(h5_file.keys())}")
            for key in h5_file.keys():
                logger.info(f"  {key}: {h5_file[key].shape}")
        
        logger.info(f"Loaded {len(self.indices)} sequences for {split} split")
    
    def _create_split_indices(self):
        """
        Create indices for the specified split
        """
        # Generate random permutation of indices
        all_indices = np.random.permutation(self.total_sequences)
        
        # Calculate split boundaries
        train_end = int(self.total_sequences * self.split_ratio['train'])
        val_end = train_end + int(self.total_sequences * self.split_ratio['val'])
        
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
    
    def apply_hierarchical_masking(self, input_ids, attention_mask):
        """
        Apply hierarchical masking to the input sequence
        
        This uses three levels of masking:
        1. Local masking: Randomly mask individual tokens
        2. Intermediate masking: Mask contiguous regions (~gene size)
        3. Global masking: Mask large regions (~genomic islands)
        
        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask (1 for tokens, 0 for padding)
            
        Returns:
            masked_input_ids: Input IDs with masks applied
            masked_labels: Labels for masked tokens (-100 for non-masked)
        """
        # Make a copy of the input IDs
        masked_input_ids = input_ids.clone()
        
        # Create labels tensor initialized with -100 (ignore index)
        masked_labels = torch.full_like(input_ids, -100)
        
        # Get sequence length from attention mask
        seq_len = attention_mask.sum().item()
        
        # Level 1: Local masking (15%)
        local_mask_prob = 0.15
        for i in range(seq_len):
            if random.random() < local_mask_prob:
                masked_labels[i] = input_ids[i]  # Save original token
                masked_input_ids[i] = self.mask_token_id  # Replace with mask token
        
        # Level 2: Intermediate masking (gene-sized regions, ~900bp)
        if seq_len > 1000:  # Only apply if sequence is long enough
            intermediate_mask_prob = 0.25
            avg_gene_size = 900
            std_gene_size = 300
            
            i = 0
            while i < seq_len:
                if random.random() < intermediate_mask_prob:
                    # Determine length of contiguous mask (gene size)
                    mask_length = int(random.gauss(avg_gene_size, std_gene_size))
                    mask_length = max(50, min(mask_length, seq_len - i))  # Ensure reasonable length
                    
                    # Apply mask
                    for j in range(i, i + mask_length):
                        if j < seq_len:
                            if masked_labels[j] == -100:  # Don't overwrite local masks
                                masked_labels[j] = input_ids[j]
                                masked_input_ids[j] = self.mask_token_id
                    
                    i += mask_length
                else:
                    i += max(1, avg_gene_size // 10)  # Skip ahead a bit
        
        # Level 3: Global masking (large regions, ~5-10% of genome)
        if seq_len > 5000:  # Only apply to long sequences
            global_mask_prob = 0.4
            min_region_size = max(1000, int(seq_len * 0.05))
            max_region_size = max(2000, int(seq_len * 0.10))
            
            # Try up to 2 global regions
            for _ in range(2):
                if random.random() < global_mask_prob:
                    # Determine region size
                    region_size = random.randint(min_region_size, max_region_size)
                    
                    # Determine region start (avoid end overflow)
                    max_start = max(0, seq_len - region_size - 1)
                    region_start = random.randint(0, max_start)
                    
                    # Apply mask
                    for i in range(region_start, region_start + region_size):
                        if i < seq_len:
                            if masked_labels[i] == -100:  # Don't overwrite other masks
                                masked_labels[i] = input_ids[i]
                                masked_input_ids[i] = self.mask_token_id
        
        return masked_input_ids, masked_labels
    
    def apply_simple_masking(self, input_ids, attention_mask):
        """
        Apply simple random masking to the input sequence (BERT-style)
        
        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask (1 for tokens, 0 for padding)
            
        Returns:
            masked_input_ids: Input IDs with masks applied
            masked_labels: Labels for masked tokens (-100 for non-masked)
        """
        # Make a copy of the input IDs
        masked_input_ids = input_ids.clone()
        
        # Create labels tensor initialized with -100 (ignore index)
        masked_labels = torch.full_like(input_ids, -100)
        
        # Get actual sequence length from attention mask
        seq_len = attention_mask.sum().item()
        
        # Apply masking
        for i in range(seq_len):
            if random.random() < self.mask_prob:
                masked_labels[i] = input_ids[i]  # Save original token
                masked_input_ids[i] = self.mask_token_id  # Replace with mask token
        
        return masked_input_ids, masked_labels
    
    def __getitem__(self, idx):
        """
        Get a single item from the dataset
        
        This implementation opens and closes the HDF5 file for each item,
        which makes it compatible with multiprocessing.
        """
        # Get the actual index in the HDF5 file
        h5_idx = self.indices[idx]
        
        # Open HDF5 file, read data, and close immediately
        with h5py.File(self.hdf5_path, 'r') as h5_file:
            # Get data from HDF5 file
            input_ids = torch.tensor(h5_file['input_ids'][h5_idx][:self.max_length])
            attention_mask = torch.tensor(h5_file['attention_mask'][h5_idx][:self.max_length])
            sequence_id = h5_file['id'][h5_idx].decode('utf-8') if isinstance(h5_file['id'][h5_idx], bytes) else h5_file['id'][h5_idx]
            
            # Get description if available
            description = None
            if self.has_description:
                description = h5_file['description'][h5_idx]
                description = description.decode('utf-8') if isinstance(description, bytes) else description
            
            # Get original sequence if available
            sequence = None
            if self.has_sequence:
                sequence = h5_file['sequence'][h5_idx]
                sequence = sequence.decode('utf-8') if isinstance(sequence, bytes) else sequence
        
        # Apply masking strategy
        if self.use_hierarchical_masking:
            masked_input_ids, labels = self.apply_hierarchical_masking(input_ids, attention_mask)
        else:
            masked_input_ids, labels = self.apply_simple_masking(input_ids, attention_mask)
        
        return {
            'id': sequence_id,
            'input_ids': input_ids,
            'masked_input_ids': masked_input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
            'description': description,
            'sequence': sequence
        }


def create_data_loaders(
    hdf5_path,
    batch_size=8,
    num_workers=0,  # Start with 0 for debugging
    use_hierarchical_masking=True,
    random_seed=42
):
    """
    Create data loaders for training and validation
    
    Args:
        hdf5_path: Path to the HDF5 file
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
    train_dataset = GenomicHDF5Dataset(
        hdf5_path=hdf5_path,
        split='train',
        use_hierarchical_masking=use_hierarchical_masking,
        random_seed=random_seed
    )
    
    val_dataset = GenomicHDF5Dataset(
        hdf5_path=hdf5_path,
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


def analyze_token_distribution(hdf5_path, sample_size=1000, output_dir=None):
    """
    Analyze the distribution of token IDs in the HDF5 file
    to determine appropriate vocab_size
    
    Args:
        hdf5_path: Path to the HDF5 file
        sample_size: Number of sequences to sample
        output_dir: Directory to save visualization (optional)
        
    Returns:
        Dict with token distribution statistics
    """
    import matplotlib.pyplot as plt
    
    try:
        with h5py.File(hdf5_path, 'r') as h5_file:
            total_sequences = len(h5_file['id'])
            
            # Sample random sequences
            sample_indices = random.sample(range(total_sequences), 
                                          min(sample_size, total_sequences))
            sample_data = h5_file['input_ids'][sample_indices]
            
            # Analyze token distribution
            all_tokens = sample_data.flatten()
            unique_tokens, counts = np.unique(all_tokens, return_counts=True)
            
            # Plot token distribution
            plt.figure(figsize=(12, 6))
            plt.bar(unique_tokens, counts)
            plt.title('Token ID Distribution')
            plt.xlabel('Token ID')
            plt.ylabel('Count')
            plt.xticks(unique_tokens)
            
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
                plt.savefig(os.path.join(output_dir, 'token_distribution.png'))
            
            plt.close()
            
            # Compute statistics
            min_token = np.min(all_tokens)
            max_token = np.max(all_tokens)
            
            # Recommend vocab_size
            recommended_vocab_size = max_token + 1
            
            logger.info(f"Token ID Distribution:")
            logger.info(f"  Min token ID: {min_token}")
            logger.info(f"  Max token ID: {max_token}")
            logger.info(f"  Unique tokens: {len(unique_tokens)}")
            logger.info(f"  Recommended vocab_size: {recommended_vocab_size}")
            
            # Print top tokens by frequency
            sorted_indices = np.argsort(counts)[::-1]
            logger.info("Top 10 tokens by frequency:")
            for i in range(min(10, len(unique_tokens))):
                token_id = unique_tokens[sorted_indices[i]]
                token_count = counts[sorted_indices[i]]
                frequency = token_count / len(all_tokens)
                logger.info(f"  Token {token_id}: {token_count} occurrences ({frequency:.4f})")
            
            return {
                'min_token': min_token,
                'max_token': max_token,
                'unique_tokens': unique_tokens.tolist(),
                'counts': counts.tolist(),
                'recommended_vocab_size': recommended_vocab_size
            }
    except Exception as e:
        logger.error(f"Error analyzing token distribution: {e}")
        return None
