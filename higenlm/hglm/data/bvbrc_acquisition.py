"""
BV-BRC Data Acquisition Module

This module provides functionality to acquire bacterial genome data from the 
BV-BRC (Bacterial and Viral Bioinformatics Resource Center) database for 
training the integrated HiGenLM-Bacformer model.
"""

import requests
import json
import time
import logging
import os
from typing import List, Dict, Optional, Tuple
import pandas as pd
from pathlib import Path
import gzip
from Bio import SeqIO
from io import StringIO
import h5py
import numpy as np

logger = logging.getLogger(__name__)

class BVBRCDataAcquisition:
    """
    Class to handle data acquisition from BV-BRC API for bacterial genomes.
    """
    
    def __init__(self, base_url: str = "https://www.bv-brc.org/api"):
        self.base_url = base_url
        self.session = requests.Session()
        self.session.headers.update({
            'Accept': 'application/json'
        })
        
    def search_genomes(self, 
                      limit: int = 25,
                      offset: int = 0,
                      genome_status: str = "Complete",
                      taxonomic_level: str = "species") -> List[Dict]:
        """
        Search for bacterial genomes in BV-BRC database.
        
        Args:
            limit: Number of genomes to retrieve per request (max 25 for API)
            offset: Starting offset for pagination
            genome_status: Genome completion status (Complete, WGS, etc.)
            taxonomic_level: Taxonomic level filter
            
        Returns:
            List of genome metadata dictionaries
        """
        
        url = f"{self.base_url}/genome/"
        
        # Use simple GET request with limit parameter
        params = {
            'limit': min(limit, 25)  # API seems to have a limit of 25
        }
        
        try:
            response = self.session.get(url, params=params)
            response.raise_for_status()
            genomes = response.json()
            
            # Filter for bacterial genomes if the API returns mixed results
            filtered_genomes = []
            for genome in genomes:
                if genome.get('superkingdom') == 'Bacteria':
                    # Filter by genome status if specified
                    if genome_status and genome.get('genome_status') != genome_status:
                        continue
                    filtered_genomes.append(genome)
            
            return filtered_genomes
            
        except requests.RequestException as e:
            logger.error(f"Error searching genomes: {e}")
            return []
    
    def get_genome_features(self, genome_id: str) -> List[Dict]:
        """
        Get genomic features (genes, proteins) for a specific genome.
        
        Args:
            genome_id: BV-BRC genome identifier
            
        Returns:
            List of genomic features
        """
        
        query = f"eq(genome_id,{genome_id})&eq(feature_type,CDS)&select(patric_id,genome_id,sequence_id,feature_type,start,end,strand,gene,locus_tag,product,aa_sequence,na_sequence)"
        
        url = f"{self.base_url}/genome_feature/"
        
        try:
            response = self.session.get(url, params={'rql': query})
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            logger.error(f"Error getting genome features for {genome_id}: {e}")
            return []
    
    def get_genome_sequence(self, genome_id: str) -> Optional[str]:
        """
        Get the full genomic sequence for a genome.
        
        Args:
            genome_id: BV-BRC genome identifier
            
        Returns:
            Genomic sequence string or None if failed
        """
        
        query = f"eq(genome_id,{genome_id})"
        url = f"{self.base_url}/genome_sequence/"
        
        try:
            response = self.session.get(url, params={'rql': query})
            response.raise_for_status()
            sequences = response.json()
            
            # Concatenate all sequences (chromosomes + plasmids)
            full_sequence = ""
            for seq_record in sequences:
                if 'sequence' in seq_record:
                    full_sequence += seq_record['sequence']
                    
            return full_sequence
        except requests.RequestException as e:
            logger.error(f"Error getting genome sequence for {genome_id}: {e}")
            return None
    
    def download_genome_batch(self, 
                             genome_ids: List[str],
                             output_dir: str,
                             include_sequences: bool = True,
                             batch_delay: float = 1.0) -> List[Dict]:
        """
        Download a batch of genomes with their features and sequences.
        
        Args:
            genome_ids: List of genome IDs to download
            output_dir: Directory to save the data
            include_sequences: Whether to include full genomic sequences
            batch_delay: Delay between requests to avoid overwhelming the API
            
        Returns:
            List of processed genome data
        """
        
        processed_genomes = []
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for i, genome_id in enumerate(genome_ids):
            logger.info(f"Processing genome {i+1}/{len(genome_ids)}: {genome_id}")
            
            # Get genome features (proteins)
            features = self.get_genome_features(genome_id)
            if not features:
                logger.warning(f"No features found for genome {genome_id}")
                continue
            
            # Get genomic sequence if requested
            genomic_sequence = None
            if include_sequences:
                genomic_sequence = self.get_genome_sequence(genome_id)
                if not genomic_sequence:
                    logger.warning(f"No sequence found for genome {genome_id}")
                    continue
            
            # Process the data
            genome_data = {
                'genome_id': genome_id,
                'genomic_sequence': genomic_sequence,
                'features': features,
                'protein_sequences': [f.get('aa_sequence', '') for f in features if f.get('aa_sequence')],
                'gene_coordinates': [(f.get('start'), f.get('end')) for f in features],
                'gene_names': [f.get('gene', f.get('locus_tag', '')) for f in features]
            }
            
            processed_genomes.append(genome_data)
            
            # Save individual genome data
            genome_file = output_path / f"{genome_id}.json"
            with open(genome_file, 'w') as f:
                json.dump(genome_data, f, indent=2)
            
            # Rate limiting
            time.sleep(batch_delay)
        
        return processed_genomes
    
    def create_integrated_dataset(self,
                                genomes_data: List[Dict],
                                output_file: str,
                                vocab_size: int = 5,
                                max_sequence_length: int = 50000) -> None:
        """
        Create HDF5 dataset compatible with both HiGenLM and Bacformer.
        
        Args:
            genomes_data: List of processed genome data
            output_file: Path to output HDF5 file
            vocab_size: Vocabulary size for nucleotide encoding
            max_sequence_length: Maximum sequence length to include
        """
        
        logger.info(f"Creating integrated dataset with {len(genomes_data)} genomes")
        
        # Nucleotide to integer mapping
        nucleotide_map = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'N': 4}
        
        processed_data = []
        
        for genome_data in genomes_data:
            try:
                # Process genomic sequence for HiGenLM
                genomic_seq = genome_data['genomic_sequence']
                if not genomic_seq or len(genomic_seq) > max_sequence_length:
                    continue
                
                # Convert nucleotides to integers
                input_ids = []
                for nucleotide in genomic_seq.upper():
                    input_ids.append(nucleotide_map.get(nucleotide, 4))  # Default to N
                
                # Create attention mask
                attention_mask = [1] * len(input_ids)
                
                # Pad sequences to max length if needed
                if len(input_ids) < max_sequence_length:
                    padding_length = max_sequence_length - len(input_ids)
                    input_ids.extend([4] * padding_length)  # Pad with N
                    attention_mask.extend([0] * padding_length)  # Pad attention mask
                
                # Process protein sequences for Bacformer
                protein_sequences = genome_data['protein_sequences']
                
                # Create combined data structure
                combined_data = {
                    'genome_id': genome_data['genome_id'],
                    'input_ids': np.array(input_ids, dtype=np.int32),
                    'attention_mask': np.array(attention_mask, dtype=np.int32),
                    'protein_sequences': protein_sequences,
                    'gene_coordinates': genome_data['gene_coordinates'],
                    'gene_names': genome_data['gene_names']
                }
                
                processed_data.append(combined_data)
                
            except Exception as e:
                logger.error(f"Error processing genome {genome_data['genome_id']}: {e}")
                continue
        
        # Save to HDF5
        with h5py.File(output_file, 'w') as f:
            # Store genomic data (HiGenLM format)
            f.create_dataset('id', data=[d['genome_id'].encode() for d in processed_data])
            f.create_dataset('input_ids', data=np.array([d['input_ids'] for d in processed_data]))
            f.create_dataset('attention_mask', data=np.array([d['attention_mask'] for d in processed_data]))
            
            # Store protein data (Bacformer format)
            # Note: Protein sequences need to be converted to embeddings separately
            protein_data = []
            for d in processed_data:
                # Join protein sequences with separator for now
                protein_string = ",".join(d['protein_sequences'][:1000])  # Limit to first 1000 proteins
                protein_data.append(protein_string.encode())
            
            f.create_dataset('protein_sequences', data=protein_data)
            
            # Store metadata
            f.attrs['vocab_size'] = vocab_size
            f.attrs['max_sequence_length'] = max_sequence_length
            f.attrs['num_samples'] = len(processed_data)
        
        logger.info(f"Saved integrated dataset with {len(processed_data)} samples to {output_file}")


def acquire_bvbrc_dataset(output_dir: str, 
                         num_genomes: int = 10000,
                         batch_size: int = 100) -> str:
    """
    Main function to acquire BV-BRC dataset for training.
    
    Args:
        output_dir: Directory to save the dataset
        num_genomes: Total number of genomes to acquire
        batch_size: Number of genomes to process in each batch
        
    Returns:
        Path to the created HDF5 dataset file
    """
    
    logger.info(f"Starting BV-BRC data acquisition for {num_genomes} genomes")
    
    # Initialize BV-BRC client
    bvbrc = BVBRCDataAcquisition()
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Search for genomes
    all_genomes = []
    offset = 0
    
    while len(all_genomes) < num_genomes:
        logger.info(f"Searching genomes: offset {offset}")
        genomes_batch = bvbrc.search_genomes(limit=batch_size, offset=offset)
        
        if not genomes_batch:
            logger.warning("No more genomes found")
            break
            
        all_genomes.extend(genomes_batch)
        offset += batch_size
        
        # Rate limiting
        time.sleep(1.0)
    
    # Limit to requested number
    all_genomes = all_genomes[:num_genomes]
    logger.info(f"Found {len(all_genomes)} genomes")
    
    # Extract genome IDs
    genome_ids = [g['genome_id'] for g in all_genomes]
    
    # Download genomes in batches
    all_genome_data = []
    for i in range(0, len(genome_ids), batch_size):
        batch_ids = genome_ids[i:i+batch_size]
        logger.info(f"Downloading batch {i//batch_size + 1}/{(len(genome_ids)-1)//batch_size + 1}")
        
        batch_data = bvbrc.download_genome_batch(
            batch_ids, 
            os.path.join(output_dir, 'raw_data'),
            include_sequences=True,
            batch_delay=2.0  # Longer delay to be respectful to the API
        )
        all_genome_data.extend(batch_data)
    
    # Create integrated dataset
    dataset_file = os.path.join(output_dir, 'integrated_dataset.h5')
    bvbrc.create_integrated_dataset(all_genome_data, dataset_file)
    
    logger.info(f"Dataset acquisition complete. Dataset saved to: {dataset_file}")
    return dataset_file


if __name__ == "__main__":
    # Example usage
    dataset_file = acquire_bvbrc_dataset(
        output_dir="./bvbrc_data",
        num_genomes=100,  # Start small for testing
        batch_size=10
    )
    print(f"Dataset created: {dataset_file}")
