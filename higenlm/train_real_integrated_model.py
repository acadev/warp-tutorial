#!/usr/bin/env python3
"""Train integrated model with real genomic data"""

from hglm.data.integrated_dataset_creator import create_real_integrated_dataset
from hglm.data.combined_dataset import CombinedGenomeDataset
from hglm.model.combined_model import CombinedGenomeModel

def main():
    # Create real dataset
    dataset_file = create_real_integrated_dataset(
        output_dir="./real_bvbrc_data",
        num_genomes=100,  # Start small
        max_sequence_length=10000
    )
    
    # Create dataset and model
    dataset = CombinedGenomeDataset(
        hdf5_path=dataset_file,
        protein_data_path=dataset_file,  # Same file contains both
        split='train'
    )
    
    model = CombinedGenomeModel(
        vocab_size=5,  # A, C, G, T, N
        embedding_dim=256,
        protein_embedding_dim=480,  # ESM-2 dimension
        local_window_size=512
    )
    
    # Train model
    trainer = IntegratedTrainer(
        model=model,
        train_dataset=dataset,
        output_dir="./real_model_checkpoints"
    )
    trainer.train()

if __name__ == "__main__":
    main()