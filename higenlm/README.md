# HiGenLM: Hierarchical Genome Language Model

HiGenLM is a hierarchical language model for bacterial genomes that extends context window capabilities to process entire genomic sequences. This project builds on the GenSLM approach with architectures inspired by HiSAN and Evo2 to create a multi-scale representation of genomic sequences.

## Features

- **Multi-scale Representation**: Process genomic information at token, gene, and genome-wide levels
- **Extended Context**: Handle entire bacterial genomes through hierarchical attention
- **Biological Prior Integration**: Incorporate evolutionary constraints through specialized modules
- **HDF5 Support**: Efficiently process large datasets stored in HDF5 format
- **Hierarchical Pretraining**: Masked token prediction at multiple scales

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/hierarchical-genome-lm.git
cd hierarchical-genome-lm

# Install the package
pip install -e .
```

## Quick Start

### Training a model

```python
from hglm.data.dataset import GenomicHDF5Dataset
from hglm.models.hierarchical import HierarchicalGenomeModel
from hglm.training.trainer import HierarchicalTrainer

# Create datasets
train_dataset = GenomicHDF5Dataset(
    hdf5_path="path/to/genome_data.h5",
    split='train',
)

# Create model
model = HierarchicalGenomeModel(
    vocab_size=256,  # Will be automatically adjusted if needed
    embedding_dim=256,
)

# Train model
trainer = HierarchicalTrainer(
    model=model,
    train_dataset=train_dataset,
    output_dir="./output",
    batch_size=8,
    num_epochs=10,
)
trainer.train()
```

### Analyzing attention patterns

```python
from hglm.utils.visualization import visualize_attention

# Load a trained model
model = HierarchicalGenomeModel.load_from_checkpoint("./output/checkpoints/best_model.pt")

# Visualize attention patterns
visualize_attention(model, "path/to/genome_data.h5", sample_idx=0)
```

## Model Architecture

HiGenLM processes genomic sequences at three levels:

1. **Local level**: Process k-mers using local attention windows
2. **Intermediate level**: Capture gene-like structures through pooled representations
3. **Global level**: Model long-range genomic interactions across the entire genome

This hierarchical approach enables the model to handle context windows spanning entire bacterial genomes (millions of base pairs).

## Pretraining Strategy

The model uses a hierarchical masking approach for pretraining:

- **Local masking**: BERT-style random token masking (15%)
- **Intermediate masking**: Gene-sized region masking (25%)
- **Global masking**: Large genomic region masking (40%)

## Citing this work

If you use HiGenLM in your research, please cite our work:

```
@software{higenLM2025,
  author = {Your Name},
  title = {HiGenLM: Hierarchical Genome Language Model},
  year = {2025},
  url = {https://github.com/yourusername/hierarchical-genome-lm}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.
