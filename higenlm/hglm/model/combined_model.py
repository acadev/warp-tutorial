import torch
import torch.nn as nn

from hglm.model.hierarchical import HierarchicalGenomeModel
from bacformer.modeling.modeling_base import BacformerModel, BacformerConfig

class CombinedGenomeModel(nn.Module):
    def __init__(self,
                 vocab_size=5,
                 embedding_dim=256,
                 config=BacformerConfig()):
        super().__init__()

        # Initialize HiGenLM components
        self.higenlm = HierarchicalGenomeModel(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim
        )

        # Initialize Bacformer components
        self.bacformer = BacformerModel(config=config)
        
        # Add dimension adapter if needed
        if config.hidden_size != embedding_dim:
            self.dimension_adapter = nn.Linear(config.hidden_size, embedding_dim)
        else:
            self.dimension_adapter = None

    def forward(self, input_ids, protein_embeddings, attention_mask=None, special_tokens_mask=None):
        # Process input through HiGenLM
        higenlm_outputs = self.higenlm(input_ids=input_ids, attention_mask=attention_mask)

        # Create default special tokens mask if not provided
        if special_tokens_mask is None:
            batch_size, seq_len = protein_embeddings.shape[:2]
            # Create a mask with protein embedding token ID (assuming it's 0)
            special_tokens_mask = torch.zeros(batch_size, seq_len, dtype=torch.long)
            special_tokens_mask[:, :] = self.bacformer.config.prot_emb_token_id

        # Process embeddings through Bacformer
        bacformer_outputs = self.bacformer(
            protein_embeddings=protein_embeddings,
            special_tokens_mask=special_tokens_mask,
            attention_mask=attention_mask,
            return_dict=True
        )

        # We need to combine representations at the embedding level, not logits level
        # Use the local representation from HiGenLM (which has embedding_dim)
        higenlm_embeddings = higenlm_outputs['local_representation']  # [batch, seq_len, embedding_dim]
        bacformer_embeddings = bacformer_outputs.last_hidden_state    # [batch, seq_len, hidden_size]
        
        # Apply dimension adapter if needed
        if self.dimension_adapter is not None:
            bacformer_embeddings = self.dimension_adapter(bacformer_embeddings)
        
        # Combine both representations (example: averaging)
        combined_representation = (higenlm_embeddings + bacformer_embeddings) / 2

        return {
            "combined_representation": combined_representation,
            "higenlm_outputs": higenlm_outputs,
            "bacformer_outputs": bacformer_outputs
        }
