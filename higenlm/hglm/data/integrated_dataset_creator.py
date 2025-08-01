def create_real_integrated_dataset(output_dir: str, 
                                 num_genomes: int = 1000,
                                 max_sequence_length: int = 50000) -> str:
    """Create integrated dataset with real genomic data"""
    
    logger.info(f"Creating real integrated dataset with {num_genomes} genomes")
    
    # Initialize real data acquisition
    real_client = RealBVBRCDataAcquisition(email="ramanathana@anl.gov")
    bvbrc_client = SimpleBVBRCClient()
    
    # Get genome metadata from BV-BRC
    all_genomes = []
    offset = 0
    batch_size = 25
    
    while len(all_genomes) < num_genomes:
        genomes_batch = bvbrc_client.get_genomes(limit=batch_size)
        if not genomes_batch:
            break
        all_genomes.extend(genomes_batch)
        offset += batch_size
        time.sleep(1)  # Rate limiting
    
    # Process genomes to get real sequences
    processed_genomes = []
    for i, genome_meta in enumerate(all_genomes[:num_genomes]):
        logger.info(f"Processing genome {i+1}/{num_genomes}: {genome_meta['genome_id']}")
        
        real_data = real_client.get_real_genome_data(genome_meta)
        if real_data:
            processed_genomes.append(real_data)
        
        # Rate limiting to be respectful to APIs
        time.sleep(2)
    
    # Create HDF5 dataset
    dataset_file = os.path.join(output_dir, "real_integrated_dataset.h5")
    create_integrated_dataset(processed_genomes, dataset_file, max_sequence_length)
    
    logger.info(f"Created real dataset with {len(processed_genomes)} genomes")
    return dataset_file