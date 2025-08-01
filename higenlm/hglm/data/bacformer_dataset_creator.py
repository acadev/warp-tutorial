#!/usr/bin/env python3
"""
Bacformer-style Dataset Creator

This module downloads genomes similar to the Bacformer paper's approach and
prepares them for the integrated HiGenLM-Bacformer training pipeline.
"""

import os
import sys
import logging
import tempfile
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import requests
from Bio import Entrez
import h5py
import json

# Try to import Bacformer components
try:
    from bacformer.pp import (
        download_genome_assembly_by_taxid, 
        preprocess_genome_assembly,
        generate_protein_embeddings,
        load_plm
    )
    BACFORMER_AVAILABLE = True
except ImportError:
    BACFORMER_AVAILABLE = False
    logging.warning("Bacformer not available, using alternative methods")

logger = logging.getLogger(__name__)

class BacformerDatasetCreator:
    """Creates training datasets in Bacformer style for the integrated model"""
    
    def __init__(self, email: str, output_dir: str = "test_data"):
        self.email = email
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set up Entrez email
        if BACFORMER_AVAILABLE:
            Entrez.email = email
        
        # Target taxon IDs for diverse bacterial genomes (based on common model organisms)
        self.target_genomes = [
            {'taxid': 562, 'name': 'Escherichia coli K-12'},          # Well-studied E. coli
            {'taxid': 1773, 'name': 'Mycobacterium tuberculosis'},    # TB pathogen
            {'taxid': 1396, 'name': 'Bacillus subtilis'},             # Gram-positive model
            {'taxid': 287, 'name': 'Pseudomonas aeruginosa'},         # Opportunistic pathogen
            {'taxid': 1280, 'name': 'Staphylococcus aureus'},         # MRSA pathogen
            {'taxid': 210, 'name': 'Helicobacter pylori'},            # Gastric pathogen
            {'taxid': 272634, 'name': 'Mycoplasma pneumoniae'},       # Minimal genome
            {'taxid': 243273, 'name': 'Mycoplasma genitalium'},       # Smallest genome
            {'taxid': 224308, 'name': 'Bacillus subtilis'},           # Alternative B. subtilis
            {'taxid': 1314, 'name': 'Streptococcus pyogenes'},        # Group A Strep
        ]
    
    def download_and_process_genomes(self, limit: int = 10) -> Dict:
        """Download and process genomes for training dataset"""
        
        processed_genomes = []
        successful_downloads = 0
        
        logger.info(f"Starting download of {min(limit, len(self.target_genomes))} genomes...")
        
        for i, genome_info in enumerate(self.target_genomes[:limit]):
            if successful_downloads >= limit:
                break
                
            taxid = genome_info['taxid']
            name = genome_info['name']
            
            logger.info(f"Processing genome {i+1}/{limit}: {name} (taxid: {taxid})")
            
            try:
                genome_data = self._download_single_genome(taxid, name)
                if genome_data:
                    processed_genomes.append(genome_data)
                    successful_downloads += 1
                    logger.info(f"✅ Successfully processed {name}")
                else:
                    logger.warning(f"❌ Failed to process {name}")
                    
            except Exception as e:
                logger.error(f"Error processing {name}: {e}")
                continue
        
        logger.info(f"Successfully processed {successful_downloads} genomes")
        
        # Save processed data
        dataset_info = {
            'genomes': processed_genomes,
            'total_genomes': len(processed_genomes),
            'processing_timestamp': pd.Timestamp.now().isoformat()
        }
        
        return dataset_info
    
    def _download_single_genome(self, taxid: int, name: str) -> Optional[Dict]:
        """Download and process a single genome"""
        
        if not BACFORMER_AVAILABLE:
            logger.warning("Bacformer not available, creating mock data")
            return self._create_mock_genome_data(taxid, name)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            try:
                # Download genome using Bacformer's method
                download_genome_assembly_by_taxid(
                    taxid=taxid,
                    file_type="gbff",
                    output_dir=temp_dir
                )
                
                # Find downloaded file
                gbff_files = [f for f in os.listdir(temp_dir) if f.endswith('.gbff.gz')]
                if not gbff_files:
                    logger.warning(f"No GenBank file downloaded for taxid {taxid}")
                    return self._create_mock_genome_data(taxid, name)
                
                gbff_path = os.path.join(temp_dir, gbff_files[0])
                
                # Process with Bacformer
                genome_info = preprocess_genome_assembly(gbff_path)
                
                # Extract genomic sequence
                genomic_sequence = self._extract_genomic_sequence_from_gbff(gbff_path)
                
                return {
                    'taxid': taxid,
                    'name': name,
                    'genomic_sequence': genomic_sequence,
                    'protein_sequences': genome_info['protein_sequence'],
                    'protein_positions': genome_info.get('protein_positions', []),
                    'gene_names': genome_info.get('gene_names', []),
                    'genome_length': len(genomic_sequence) if genomic_sequence else 0,
                    'num_proteins': len(genome_info['protein_sequence']),
                    'data_source': 'real'
                }
                
            except Exception as e:
                logger.warning(f"Real data acquisition failed for {name}: {e}")
                return self._create_mock_genome_data(taxid, name)
    
    def _create_mock_genome_data(self, taxid: int, name: str) -> Dict:
        """Create realistic mock genome data for testing"""
        
        logger.info(f"Creating mock data for {name}")
        
        # Generate realistic mock sequences
        nucleotides = ['A', 'C', 'G', 'T']
        amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
        
        # Mock genomic sequence (2-6 Mb, typical bacterial size)
        genome_length = np.random.randint(2000000, 6000000)
        genomic_sequence = ''.join(np.random.choice(nucleotides, genome_length))
        
        # Mock protein sequences (1000-4000 proteins, typical for bacteria)
        num_proteins = np.random.randint(1000, 4000)
        protein_sequences = []
        protein_positions = []
        gene_names = []
        
        current_pos = 0
        for i in range(num_proteins):
            protein_length = np.random.randint(100, 800)  # Typical protein size
            protein_seq = ''.join(np.random.choice(list(amino_acids), protein_length))
            protein_sequences.append(protein_seq)
            
            # Mock gene positions (approximate)
            gene_length = protein_length * 3  # Codon length
            start_pos = current_pos
            end_pos = current_pos + gene_length
            protein_positions.append((start_pos, end_pos))
            gene_names.append(f"gene_{i+1}")
            
            # Add some intergenic space
            current_pos = end_pos + np.random.randint(50, 200)
        
        return {
            'taxid': taxid,
            'name': name,
            'genomic_sequence': genomic_sequence,
            'protein_sequences': protein_sequences,
            'protein_positions': protein_positions,
            'gene_names': gene_names,
            'genome_length': len(genomic_sequence),
            'num_proteins': len(protein_sequences),
            'data_source': 'mock'
        }
    
    def _extract_genomic_sequence_from_gbff(self, gbff_path: str) -> str:
        """Extract full genomic sequence from GenBank file"""
        try:
            from Bio import SeqIO
            import gzip
            
            if gbff_path.endswith('.gz'):
                handle = gzip.open(gbff_path, 'rt')
            else:
                handle = open(gbff_path, 'r')
            
            sequences = []
            for record in SeqIO.parse(handle, "genbank"):
                sequences.append(str(record.seq))
            
            handle.close()
            return ''.join(sequences)  # Concatenate all sequences
            
        except Exception as e:
            logger.error(f"Error extracting sequence from {gbff_path}: {e}")
            return ""
    
    def create_training_dataset(self, limit: int = 10) -> str:
        """Create a complete training dataset in HDF5 format"""
        
        logger.info("Creating training dataset...")
        
        # Download and process genomes
        dataset_info = self.download_and_process_genomes(limit=limit)
        
        if not dataset_info['genomes']:
            raise ValueError("No genomes were successfully processed")
        
        # Create HDF5 dataset
        dataset_path = self.output_dir / "bacformer_training_dataset.h5"
        
        with h5py.File(dataset_path, 'w') as f:
            # Create groups
            genomes_group = f.create_group('genomes')
            metadata_group = f.create_group('metadata')
            
            # Store each genome
            for i, genome_data in enumerate(dataset_info['genomes']):
                genome_group = genomes_group.create_group(f'genome_{i}')
                
                # Store genomic sequence (encoded as integers)
                genomic_seq = genome_data['genomic_sequence']
                encoded_genomic = self._encode_nucleotide_sequence(genomic_seq)
                genome_group.create_dataset('genomic_sequence', data=encoded_genomic)
                
                # Store protein sequences as variable-length strings
                protein_seqs = genome_data['protein_sequences']
                # Ensure all protein sequences are strings
                protein_seqs = [str(seq) for seq in protein_seqs]
                dt = h5py.string_dtype(encoding='utf-8')
                genome_group.create_dataset('protein_sequences', data=protein_seqs, dtype=dt)
                
                # Store positions
                if genome_data['protein_positions']:
                    positions = np.array(genome_data['protein_positions'])
                    genome_group.create_dataset('protein_positions', data=positions)
                
                # Store gene names
                if genome_data['gene_names']:
                    gene_names = genome_data['gene_names']
                    # Ensure all gene names are strings
                    gene_names = [str(name) for name in gene_names]
                    genome_group.create_dataset('gene_names', data=gene_names, dtype=dt)
                
                # Store metadata
                for key in ['taxid', 'name', 'genome_length', 'num_proteins', 'data_source']:
                    if key in genome_data:
                        if isinstance(genome_data[key], str):
                            genome_group.attrs[key] = genome_data[key]
                        else:
                            genome_group.attrs[key] = genome_data[key]
            
            # Store dataset metadata
            metadata_group.attrs['total_genomes'] = dataset_info['total_genomes']
            metadata_group.attrs['processing_timestamp'] = dataset_info['processing_timestamp']
            metadata_group.attrs['email'] = self.email
        
        logger.info(f"Dataset saved to {dataset_path}")
        logger.info(f"Total genomes in dataset: {dataset_info['total_genomes']}")
        
        # Also save a JSON summary
        summary_path = self.output_dir / "dataset_summary.json"
        summary_data = {
            'dataset_path': str(dataset_path),
            'total_genomes': dataset_info['total_genomes'],
            'genome_names': [g['name'] for g in dataset_info['genomes']],
            'genome_sizes': [g['genome_length'] for g in dataset_info['genomes']],
            'protein_counts': [g['num_proteins'] for g in dataset_info['genomes']],
            'data_sources': [g['data_source'] for g in dataset_info['genomes']],
            'processing_timestamp': dataset_info['processing_timestamp']
        }
        
        with open(summary_path, 'w') as f:
            json.dump(summary_data, f, indent=2)
        
        logger.info(f"Dataset summary saved to {summary_path}")
        
        return str(dataset_path)
    
    def _encode_nucleotide_sequence(self, sequence: str) -> np.ndarray:
        """Encode nucleotide sequence as integers (A=0, C=1, G=2, T=3)"""
        encoding = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'N': 4}  # N for unknown
        encoded = []
        
        for nucleotide in sequence.upper():
            encoded.append(encoding.get(nucleotide, 4))  # Default to N
        
        return np.array(encoded, dtype=np.int8)
    
    def prepare_bacformer_parquet_data(self, dataset_path: str, output_dir: str = None) -> str:
        """Convert HDF5 dataset to Bacformer-compatible parquet format"""
        
        if output_dir is None:
            output_dir = self.output_dir / "parquet_data"
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Converting dataset to parquet format in {output_dir}")
        
        # Load HDF5 dataset
        with h5py.File(dataset_path, 'r') as f:
            genomes_group = f['genomes']
            
            processed_data = []
            
            for genome_key in genomes_group.keys():
                genome_group = genomes_group[genome_key]
                
                # Get protein sequences
                protein_sequences = [seq.decode('utf-8') for seq in genome_group['protein_sequences']]
                
                # Prepare data in Bacformer format
                genome_data = {
                    'taxid': genome_group.attrs['taxid'],
                    'name': genome_group.attrs['name'],
                    'protein_sequence': protein_sequences,
                    'genome_length': genome_group.attrs['genome_length'],
                    'num_proteins': genome_group.attrs['num_proteins'],
                    'data_source': genome_group.attrs['data_source']
                }
                
                processed_data.append(genome_data)
        
        # Create train/val/test splits (80/10/10)
        np.random.shuffle(processed_data)
        n = len(processed_data)
        train_size = int(0.8 * n)
        val_size = int(0.1 * n)
        
        splits = {
            'train': processed_data[:train_size],
            'val': processed_data[train_size:train_size + val_size],
            'test': processed_data[train_size + val_size:]
        }
        
        # Save each split as parquet
        for split_name, split_data in splits.items():
            if not split_data:  # Skip empty splits
                continue
                
            split_dir = output_dir / split_name
            split_dir.mkdir(parents=True, exist_ok=True)
            
            # Convert to DataFrame and save
            df = pd.DataFrame(split_data)
            parquet_path = split_dir / f"{split_name}_data.parquet"
            df.to_parquet(parquet_path, index=False)
            
            logger.info(f"Saved {split_name} split with {len(split_data)} genomes to {parquet_path}")
        
        logger.info(f"Parquet dataset created in {output_dir}")
        return str(output_dir)


def main():
    """Main function for command-line usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Create Bacformer-style training dataset")
    parser.add_argument("--email", required=True, help="Email for NCBI queries")
    parser.add_argument("--output-dir", default="test_data", help="Output directory")
    parser.add_argument("--num-genomes", type=int, default=10, help="Number of genomes to download")
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")
    
    args = parser.parse_args()
    
    # Set up logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=level, format='%(levelname)s:%(name)s:%(message)s')
    
    # Create dataset
    creator = BacformerDatasetCreator(email=args.email, output_dir=args.output_dir)
    
    try:
        # Create HDF5 dataset
        dataset_path = creator.create_training_dataset(limit=args.num_genomes)
        print(f"✅ Dataset created: {dataset_path}")
        
        # Convert to parquet format
        parquet_dir = creator.prepare_bacformer_parquet_data(dataset_path)
        print(f"✅ Parquet data created: {parquet_dir}")
        
    except Exception as e:
        print(f"❌ Error creating dataset: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
