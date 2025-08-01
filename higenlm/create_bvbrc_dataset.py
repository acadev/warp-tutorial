#!/usr/bin/env python3
"""
Simplified BV-BRC Dataset Creation Script

This script creates a dataset for training the integrated HiGenLM-Bacformer model
using the current BV-BRC API format.
"""

import requests
import json
import time
import logging
import os
from typing import List, Dict, Optional
import h5py
import numpy as np
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SimpleBVBRCClient:
    """Simplified BV-BRC API client for the current API format."""
    
    def __init__(self, base_url: str = "https://www.bv-brc.org/api"):
        self.base_url = base_url
        self.session = requests.Session()
        self.session.headers.update({'Accept': 'application/json'})
    
    def get_genomes(self, limit: int = 25) -> List[Dict]:
        """Get bacterial genomes from BV-BRC API."""
        url = f"{self.base_url}/genome/"
        
        try:
            # Try without parameters first, as seen in our test
            response = self.session.get(url)
            response.raise_for_status()
            genomes = response.json()
            
            # Filter for bacterial genomes with complete sequences
            bacterial_genomes = []
            for genome in genomes:
                if (genome.get('superkingdom') == 'Bacteria' and 
                    genome.get('genome_length', 0) > 1000):  # Filter out very small genomes
                    bacterial_genomes.append(genome)
            
            logger.info(f"Found {len(bacterial_genomes)} bacterial genomes out of {len(genomes)} total")
            return bacterial_genomes
            
        except requests.RequestException as e:
            logger.error(f"Error fetching genomes: {e}")
            return []
    
    def create_mock_sequences(self, genomes: List[Dict]) -> List[Dict]:
        """
        Create mock genomic and protein sequences for demonstration.
        In a real implementation, you would fetch actual sequences from NCBI or other sources.
        """
        processed_genomes = []
        
        # Mock nucleotide patterns
        nucleotides = ['A', 'C', 'G', 'T']
        
        for genome in genomes:
            genome_length = genome.get('genome_length', 1000000)
            # Cap sequence length for memory efficiency
            sequence_length = min(genome_length, 10000)
            
            # Generate mock genomic sequence
            genomic_sequence = ''.join(np.random.choice(nucleotides, sequence_length))
            
            # Generate mock protein sequences (based on CDS count)
            num_proteins = genome.get('cds', 100)
            protein_sequences = []
            
            # Standard amino acids
            amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
            
            for _ in range(min(num_proteins, 50)):  # Limit to 50 proteins for demo
                protein_length = np.random.randint(50, 500)
                protein_seq = ''.join(np.random.choice(list(amino_acids), protein_length))
                protein_sequences.append(protein_seq)
            
            processed_genome = {
                'genome_id': genome['genome_id'],
                'genome_name': genome.get('genome_name', ''),
                'species': genome.get('species', ''),
                'genomic_sequence': genomic_sequence,
                'protein_sequences': protein_sequences,
                'genome_length': sequence_length,
                'num_proteins': len(protein_sequences),
                'gc_content': genome.get('gc_content', 50.0)
            }
            
            processed_genomes.append(processed_genome)
            logger.info(f"Processed genome {genome['genome_id']}: {sequence_length}bp, {len(protein_sequences)} proteins")
        
        return processed_genomes

def create_integrated_dataset(genomes_data: List[Dict], 
                            output_file: str,
                            max_sequence_length: int = 10000) -> None:
    """Create HDF5 dataset compatible with both HiGenLM and Bacformer."""
    
    logger.info(f"Creating integrated dataset with {len(genomes_data)} genomes")
    
    # Nucleotide to integer mapping (HiGenLM format)
    nucleotide_map = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'N': 4}
    
    processed_data = []
    
    for genome_data in genomes_data:
        try:
            genomic_seq = genome_data['genomic_sequence']
            if not genomic_seq:
                continue
            
            # Truncate or pad sequence
            if len(genomic_seq) > max_sequence_length:
                genomic_seq = genomic_seq[:max_sequence_length]
            
            # Convert nucleotides to integers
            input_ids = []
            for nucleotide in genomic_seq.upper():
                input_ids.append(nucleotide_map.get(nucleotide, 4))
            
            # Create attention mask
            attention_mask = [1] * len(input_ids)
            
            # Pad sequences if needed
            if len(input_ids) < max_sequence_length:
                padding_length = max_sequence_length - len(input_ids)
                input_ids.extend([4] * padding_length)  # Pad with N
                attention_mask.extend([0] * padding_length)
            
            # Process protein sequences
            protein_sequences = genome_data['protein_sequences']
            
            combined_data = {
                'genome_id': genome_data['genome_id'],
                'input_ids': np.array(input_ids, dtype=np.int32),
                'attention_mask': np.array(attention_mask, dtype=np.int32),
                'protein_sequences': protein_sequences,
                'metadata': {
                    'genome_name': genome_data['genome_name'],
                    'species': genome_data['species'],
                    'gc_content': genome_data['gc_content'],
                    'num_proteins': genome_data['num_proteins']
                }
            }
            
            processed_data.append(combined_data)
            
        except Exception as e:
            logger.error(f"Error processing genome {genome_data['genome_id']}: {e}")
            continue
    
    # Save to HDF5
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with h5py.File(output_file, 'w') as f:
        # Store genomic data (HiGenLM format)
        f.create_dataset('id', data=[d['genome_id'].encode() for d in processed_data])
        f.create_dataset('input_ids', data=np.array([d['input_ids'] for d in processed_data]))
        f.create_dataset('attention_mask', data=np.array([d['attention_mask'] for d in processed_data]))
        
        # Store protein data (Bacformer format)
        protein_data = []
        for d in processed_data:
            # Join protein sequences with separator
            protein_string = "|".join(d['protein_sequences'][:100])  # Limit to first 100 proteins
            protein_data.append(protein_string.encode())
        
        f.create_dataset('protein_sequences', data=protein_data)
        
        # Store metadata
        f.create_dataset('genome_names', data=[d['metadata']['genome_name'].encode() for d in processed_data])
        f.create_dataset('species', data=[d['metadata']['species'].encode() for d in processed_data])
        f.create_dataset('gc_content', data=[d['metadata']['gc_content'] for d in processed_data])
        f.create_dataset('num_proteins', data=[d['metadata']['num_proteins'] for d in processed_data])
        
        # Store dataset attributes
        f.attrs['vocab_size'] = 5
        f.attrs['max_sequence_length'] = max_sequence_length
        f.attrs['num_samples'] = len(processed_data)
        f.attrs['nucleotide_map'] = json.dumps(nucleotide_map)
    
    logger.info(f"Saved integrated dataset with {len(processed_data)} samples to {output_file}")

def main():
    """Main function to create the BV-BRC dataset."""
    
    output_dir = "./bvbrc_dataset"
    dataset_file = os.path.join(output_dir, "integrated_dataset.h5")
    
    logger.info("Starting BV-BRC dataset creation...")
    
    # Initialize client and fetch genomes
    client = SimpleBVBRCClient()
    genomes = client.get_genomes(limit=25)  # Start with 25 genomes
    
    if not genomes:
        logger.error("No genomes found. Exiting.")
        return
    
    logger.info(f"Retrieved {len(genomes)} genomes from BV-BRC")
    
    # Process genomes (create mock sequences for demonstration)
    processed_genomes = client.create_mock_sequences(genomes)
    
    if not processed_genomes:
        logger.error("No genomes processed. Exiting.")
        return
    
    # Create integrated dataset
    create_integrated_dataset(processed_genomes, dataset_file, max_sequence_length=10000)
    
    # Verify dataset
    logger.info("Verifying created dataset...")
    with h5py.File(dataset_file, 'r') as f:
        logger.info(f"Dataset contains {f.attrs['num_samples']} samples")
        logger.info(f"Max sequence length: {f.attrs['max_sequence_length']}")
        logger.info(f"Available datasets: {list(f.keys())}")
        
        # Show sample data
        if len(f['id']) > 0:
            sample_id = f['id'][0].decode()
            sample_input_ids = f['input_ids'][0]
            sample_proteins = f['protein_sequences'][0].decode()
            
            logger.info(f"Sample genome ID: {sample_id}")
            logger.info(f"Sample input_ids shape: {sample_input_ids.shape}")
            logger.info(f"Sample proteins (first 100 chars): {sample_proteins[:100]}...")
    
    logger.info(f"Dataset creation complete! File saved to: {dataset_file}")
    return dataset_file

if __name__ == "__main__":
    dataset_file = main()
