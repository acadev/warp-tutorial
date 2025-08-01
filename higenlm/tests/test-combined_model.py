import pytest
import torch

from hglm.model.combined_model import CombinedGenomeModel
from bacformer.modeling.config import BacformerConfig


@pytest.fixture
def combined_config():
    return BacformerConfig(hidden_size=256)


def test_combined_model_init(combined_config):
    """Test initialization of CombinedGenomeModel"""
    model = CombinedGenomeModel(config=combined_config)
    assert model.higenlm is not None
    assert model.bacformer is not None


def test_combined_model_forward(combined_config):
    """Test forward pass of CombinedGenomeModel"""
    model = CombinedGenomeModel(config=combined_config)

    # Create small batch of dummy data
    batch_size = 2
    seq_len = 64
    input_ids = torch.randint(0, 5, (batch_size, seq_len))
    protein_embeddings = torch.randn(batch_size, seq_len, combined_config.hidden_size)
    attention_mask = torch.ones((batch_size, seq_len))

    outputs = model(
        input_ids=input_ids,
        protein_embeddings=protein_embeddings,
        attention_mask=attention_mask
    )

    # Check combined representation shape
    assert 'combined_representation' in outputs
    assert outputs['combined_representation'].shape == (batch_size, seq_len, combined_config.hidden_size)
