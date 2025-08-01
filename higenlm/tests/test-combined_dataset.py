import pytest
import torch
import h5py

from hglm.data.combined_dataset import CombinedGenomeDataset


@pytest.fixture
def setup_hdf5_paths(tmp_path):
    # Dummy paths for HDF5 files
    hdf5_path = tmp_path / "genomic_data.h5"
    protein_data_path = tmp_path / "protein_data.h5"

    # Create dummy HDF5 files
    with h5py.File(hdf5_path, 'w') as hdf5_file:
        # Add datasets
        hdf5_file.create_dataset('id', data=[b'seq1', b'seq2'])  # Assume this is how IDs are stored
        hdf5_file.create_dataset('input_ids', data=[[1, 2, 3, 4], [5, 6, 7, 8]])
        hdf5_file.create_dataset('attention_mask', data=[[1, 1, 1, 1], [1, 1, 1, 1]])

    with h5py.File(protein_data_path, 'w') as prot_file:
        # Assume protein sequences are comma-separated
        prot_file.create_dataset('protein_sequences', data=[b'A,B,C', b'D,E,F'])

    return hdf5_path, protein_data_path


def test_combined_dataset_length(setup_hdf5_paths):
    hdf5_path, protein_data_path = setup_hdf5_paths
    dataset = CombinedGenomeDataset(hdf5_path=hdf5_path, protein_data_path=protein_data_path)
    assert len(dataset) == 2


def test_combined_dataset_item(setup_hdf5_paths):
    hdf5_path, protein_data_path = setup_hdf5_paths
    dataset = CombinedGenomeDataset(hdf5_path=hdf5_path, protein_data_path=protein_data_path)
    item = dataset[0]

    # Check base data
    assert 'input_ids' in item
    assert 'attention_mask' in item
    assert item['input_ids'].tolist() == [1, 2, 3, 4]
    assert item['attention_mask'].tolist() == [1, 1, 1, 1]

    # Check protein embeddings
    assert 'protein_embeddings' in item
    assert item['protein_embeddings'].shape[0] == 4  # Matching input length
