#!/usr/bin/env python3
"""Test script for real data pipeline"""

import os
import sys
import logging

# Add the project root to Python path
sys.path.insert(0, '/Users/ramanathana/Work/higenlm')

from hglm.data.real_bvbrc_acquisition import RealBVBRCDataAcquisition
from hglm.data.bvbrc_client import SimpleBVBRCClient

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s:%(name)s:%(message)s'
)
logger = logging.getLogger(__name__)

# Set specific loggers to show more information
logging.getLogger('hglm.data.bvbrc_client').setLevel(logging.INFO)
logging.getLogger('hglm.data.real_bvbrc_acquisition').setLevel(logging.INFO)

def test_single_genome():
    """Test downloading and processing a single genome"""
    
    # Replace with your email
    email = "ramanathana@anl.gov"  # CHANGE THIS!
    
    logger.info("Testing single genome download...")
    
    # Initialize clients
    bvbrc_client = SimpleBVBRCClient()
    real_client = RealBVBRCDataAcquisition(email=email)
    
    # Get a few genomes from BV-BRC
    logger.info("Step 1: Fetching genomes from BV-BRC...")
    genomes = bvbrc_client.get_genomes(limit=5)
    
    if not genomes:
        logger.error("No genomes retrieved from BV-BRC")
        return False
    
    logger.info(f"✅ Retrieved {len(genomes)} genomes from BV-BRC API")
    
    # Show some metadata
    for i, genome in enumerate(genomes[:3]):
        logger.info(f"  Genome {i+1}: {genome.get('genome_name', 'Unknown')[:50]}...")
        logger.info(f"    Taxon ID: {genome.get('taxon_id', 'Unknown')}")
        logger.info(f"    Species: {genome.get('species', 'Unknown')}")
        logger.info(f"    Status: {genome.get('genome_status', 'Unknown')}")
        logger.info(f"    Quality: {genome.get('genome_quality', 'Unknown')}")
    
    # Test processing the first genome
    logger.info("\nStep 2: Processing genome data...")
    test_genome = genomes[0]
    logger.info(f"Processing: {test_genome.get('genome_id', 'Unknown')}")
    
    # Try to get real data
    real_data = real_client.get_real_genome_data(test_genome)
    
    if real_data:
        logger.info("\n✅ Successfully processed genome!")
        logger.info(f"  Genome ID: {real_data['genome_id']}")
        logger.info(f"  Genomic sequence length: {len(real_data['genomic_sequence']):,} bp")
        logger.info(f"  Number of proteins: {len(real_data['protein_sequences']):,}")
        logger.info(f"  Data source: {real_data['metadata'].get('data_source', 'real')}")
        
        # Show sample protein sequence
        if real_data['protein_sequences']:
            sample_protein = real_data['protein_sequences'][0][:50]
            logger.info(f"  Sample protein: {sample_protein}...")
        
        return True
    else:
        logger.warning(f"❌ Failed to process genome {test_genome.get('genome_id')}")
        return False

if __name__ == "__main__":
    print("🧬 Testing Real Data Pipeline")
    print("=" * 40)
    
    # Test single genome
    print("\n1. Testing single genome processing...")
    success = test_single_genome()
    
    if success:
        print("\n🎉 Test passed! Pipeline is working.")
    else:
        print("\n⚠️  Test failed. Check logs above.")
