#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Example script for analyzing bacterial genomes with a trained model.
"""

import os
import argparse
import logging
import torch
import matplotlib.pyplot as plt
import numpy as np
from hglm.data.dataset import GenomicHDF5Dataset
from hglm.models.hierarchical import HierarchicalGenomeModel
from hglm.utils.visualization import visualize_attention, visualize_genome_coverage
from hglm.utils.analysis import analyze_masked_token_prediction, extract_representations, analyze_representation_similarity

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("analysis.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Analyze bacterial genomes with a trained model")
    
    # Input arguments
    parser.add_argument("--hdf5_path", type=str, required=True, 
                        help="Path to HDF5 file containing genome data")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to trained model checkpoint")
    parser.add_argument("--output_dir", type=str, default="analysis_output",
                        help="Directory to save analysis results")
    
    # Analysis options
    parser.add_argument("--task", type=str, default="attention",
                        choices=["attention", "masked_prediction", "representation", "all"],
                        help="Analysis task to perform")
    parser.add_argument("--num_samples", type=int, default=10,
                        help="Number of genome samples to analyze")
    parser.add_argument("--genome_id", type=str, default=None,
                        help="Specific genome ID to analyze (if available)")
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Determine device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load model
    logger.info(f"Loading model from {args.model_path}")
    model = HierarchicalGenomeModel.load_from_checkpoint(args.model_path, map_location=device)
    model.to(device)
    model.eval()
    
    # Create dataset
    logger.info(f"Loading dataset from {args.hdf5_path}")
    dataset = GenomicHDF5Dataset(
        hdf5_path=args.hdf5_path,
        split='val',  # Use validation split for analysis
        use_hierarchical_masking=True  # Enable masked prediction analysis
    )
    
    # Perform requested analysis
    if args.task == "attention" or args.task == "all":
        logger.info("Performing attention visualization analysis")
        
        # Find specific genome if requested
        sample_idx = 0
        if args.genome_id:
            for i, sample in enumerate(dataset):
                if sample['id'] == args.genome_id:
                    sample_idx = i
                    break
        
        # Visualize attention for specified samples
        attention_dir = os.path.join(args.output_dir, "attention_maps")
        os.makedirs(attention_dir, exist_ok=True)
        
        for i in range(min(args.num_samples, len(dataset))):
            if i == sample_idx or not args.genome_id:  # Only process specific genome if requested
                sample = dataset[i]
                logger.info(f"Visualizing attention for sample {i}: {sample['id']}")
                visualize_attention(
                    model=model,
                    hdf5_path=args.hdf5_path,
                    sample_idx=i,
                    output_dir=os.path.join(attention_dir, f"sample_{sample['id']}")
                )
        
        # Analyze genome coverage
        visualize_genome_coverage(model, args.hdf5_path, output_dir=args.output_dir)
    
    if args.task == "masked_prediction" or args.task == "all":
        logger.info("Performing masked token prediction analysis")
        
        # Analyze masked token prediction
        metrics = analyze_masked_token_prediction(
            model=model,
            dataset=dataset,
            num_samples=args.num_samples,
            output_dir=os.path.join(args.output_dir, "masked_prediction")
        )
        
        # Log results
        logger.info(f"Masked prediction accuracy: {metrics['accuracy']:.4f}")
        for nuc, acc in metrics['per_nucleotide_accuracy'].items():
            logger.info(f"  {nuc}: {acc:.4f}")
    
    if args.task == "representation" or args.task == "all":
        logger.info("Performing representation analysis")
        
        # Extract representations
        representations = extract_representations(
            model=model,
            dataset=dataset,
            num_samples=args.num_samples
        )
        
        # Analyze representations
        metrics = analyze_representation_similarity(
            representations=representations,
            output_dir=os.path.join(args.output_dir, "representations")
        )
        
        # Log results
        logger.info("Representation similarity analysis:")
        for pair, corr in metrics['correlations'].items():
            logger.info(f"  {pair}: {corr:.4f}")
    
    logger.info("Analysis completed!")


if __name__ == "__main__":
    main()
