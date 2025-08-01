"""
Analysis utilities for hierarchical genome language model.
"""

import torch
import numpy as np
import logging
import os
import h5py
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.manifold import TSNE
from scipy.stats import pearsonr

from hglm.data.dataset import GenomicHDF5Dataset

logger = logging.getLogger(__name__)


def analyze_masked_token_prediction(model, dataset, num_samples=100, output_dir=None):
    """
    Analyze the model's performance on masked token prediction
    
    Args:
        model: Trained model
        dataset: Dataset with masked tokens
        num_samples: Number of samples to analyze
        output_dir: Directory to save analysis results
        
    Returns:
        metrics: Dictionary of prediction metrics
    """
    if output_dir is None:
        output_dir = 'prediction_analysis'
        
    os.makedirs(output_dir, exist_ok=True)
    
    # Set model to evaluation mode
    model.eval()
    device = next(model.parameters()).device
    
    # Collect true and predicted tokens
    true_tokens = []
    pred_tokens = []
    true_contexts = []  # Store context around predictions
    
    with torch.no_grad():
        for i in range(min(num_samples, len(dataset))):
            sample = dataset[i]
            
            # Move tensors to device
            input_ids = sample['input_ids'].unsqueeze(0).to(device)
            masked_input_ids = sample['masked_input_ids'].unsqueeze(0).to(device)
            attention_mask = sample['attention_mask'].unsqueeze(0).to(device)
            labels = sample['labels'].to(device)
            
            # Forward pass
            outputs = model(
                input_ids=input_ids,
                masked_input_ids=masked_input_ids,
                attention_mask=attention_mask
            )
            
            # Get predictions
            logits = outputs['combined_logits']
            preds = torch.argmax(logits, dim=-1)
            
            # Find masked positions
            mask_positions = (labels != -100).nonzero(as_tuple=True)[0]
            
            # Collect predictions and ground truth
            for pos in mask_positions:
                true_tokens.append(labels[pos].item())
                pred_tokens.append(preds[0, pos].item())
                
                # Get context (5 tokens before and after)
                context_start = max(0, pos - 5)
                context_end = min(len(input_ids[0]), pos + 6)
                context = input_ids[0, context_start:context_end].cpu().tolist()
                true_contexts.append((context, pos - context_start))
    
    # Calculate metrics
    metrics = {}
    
    # Accuracy
    correct = sum(1 for t, p in zip(true_tokens, pred_tokens) if t == p)
    total = len(true_tokens)
    accuracy = correct / total if total > 0 else 0
    metrics['accuracy'] = accuracy
    
    # Per-nucleotide accuracy
    nucleotides = ['A', 'C', 'G', 'T', 'N']
    per_nuc_accuracy = {}
    
    for i, nuc in enumerate(nucleotides):
        if i < model.vocab_size:
            nuc_indices = [j for j, t in enumerate(true_tokens) if t == i]
            if nuc_indices:
                nuc_correct = sum(1 for j in nuc_indices if pred_tokens[j] == true_tokens[j])
                per_nuc_accuracy[nuc] = nuc_correct / len(nuc_indices)
            else:
                per_nuc_accuracy[nuc] = 0
    
    metrics['per_nucleotide_accuracy'] = per_nuc_accuracy
    
    # Confusion matrix
    classes = list(range(min(5, model.vocab_size)))
    cm = confusion_matrix(true_tokens, pred_tokens, labels=classes)
    
    plt.figure(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=nucleotides[:len(classes)])
    disp.plot(cmap=plt.cm.Blues, values_format='d')
    plt.title('Nucleotide Prediction Confusion Matrix')
    
    # Save confusion matrix
    output_path = os.path.join(output_dir, 'confusion_matrix.png')
    plt.savefig(output_path)
    plt.close()
    
    # Context analysis - how does performance vary with context?
    context_size = 10  # 5 before + 5 after
    context_patterns = []
    
    # Count correct predictions for each context pattern
    for i, ((context, pos), true, pred) in enumerate(zip(true_contexts, true_tokens, pred_tokens)):
        if len(context) == context_size + 1:  # +1 for the masked token
            # Create a context pattern excluding the masked token
            pattern = context[:pos] + context[pos+1:]
            context_patterns.append((pattern, true == pred))
    
    # Find most common context patterns
    pattern_accuracy = {}
    pattern_counts = {}
    
    for pattern, correct in context_patterns:
        pattern_tuple = tuple(pattern)
        pattern_counts[pattern_tuple] = pattern_counts.get(pattern_tuple, 0) + 1
        pattern_accuracy[pattern_tuple] = pattern_accuracy.get(pattern_tuple, 0) + (1 if correct else 0)
    
    # Convert to average accuracy
    for pattern in pattern_accuracy:
        pattern_accuracy[pattern] /= pattern_counts[pattern]
    
    # Get top 10 patterns by frequency
    top_patterns = sorted(pattern_counts.items(), key=lambda x: x[1], reverse=True)[:10]
    
    # Plot accuracy for top patterns
    plt.figure(figsize=(12, 6))
    pattern_labels = [f"{nucleotides[p[0]] if p[0] < len(nucleotides) else str(p[0])}...{nucleotides[p[-1]] if p[-1] < len(nucleotides) else str(p[-1])}" for p, _ in top_patterns]
    pattern_vals = [pattern_accuracy[p] for p, _ in top_patterns]
    plt.bar(pattern_labels, pattern_vals)
    plt.title('Prediction Accuracy by Context Pattern')
    plt.xlabel('Context Pattern')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1)
    
    # Save pattern analysis
    output_path = os.path.join(output_dir, 'context_analysis.png')
    plt.savefig(output_path)
    plt.close()
    
    # Add top patterns to metrics
    metrics['top_patterns'] = {
        'patterns': [list(p) for p, _ in top_patterns],
        'counts': [c for _, c in top_patterns],
        'accuracy': [pattern_accuracy[p] for p, _ in top_patterns]
    }
    
    # Log results
    logger.info(f"Analysis complete. Overall accuracy: {accuracy:.4f}")
    logger.info(f"Per-nucleotide accuracy: {per_nuc_accuracy}")
    
    return metrics


def extract_representations(model, dataset, num_samples=100):
    """
    Extract representations from different levels of the model
    
    Args:
        model: Trained model
        dataset: Dataset to extract representations from
        num_samples: Number of samples to extract
        
    Returns:
        representations: Dictionary of representations at different levels
    """
    # Set model to evaluation mode
    model.eval()
    device = next(model.parameters()).device
    
    representations = {
        'local': [],
        'intermediate': [],
        'global': [],
        'sequences': [],
        'ids': []
    }
    
    with torch.no_grad():
        for i in range(min(num_samples, len(dataset))):
            sample = dataset[i]
            
            # Move tensors to device
            input_ids = sample['input_ids'].unsqueeze(0).to(device)
            attention_mask = sample['attention_mask'].unsqueeze(0).to(device)
            
            # Forward pass
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            
            # Extract representations
            local_repr = outputs['local_representation'][0].cpu().numpy()
            intermediate_repr = outputs['intermediate_representation'][0].cpu().numpy()
            global_repr = outputs['global_representation'][0].cpu().numpy()
            
            # Get sequence
            sequence = sample.get('sequence', None)
            if sequence is None and 'input_ids' in sample:
                # Convert token IDs to nucleotides if possible
                nucleotides = ['A', 'C', 'G', 'T', 'N']
                sequence = ''.join([nucleotides[idx] if idx < len(nucleotides) else '?' 
                                   for idx in sample['input_ids'].cpu().numpy()])
            
            # Store representations
            representations['local'].append(local_repr)
            representations['intermediate'].append(intermediate_repr)
            representations['global'].append(global_repr)
            representations['sequences'].append(sequence)
            representations['ids'].append(sample.get('id', f"sample_{i}"))
    
    return representations


def analyze_representation_similarity(representations, output_dir=None):
    """
    Analyze similarity between representations at different levels
    
    Args:
        representations: Dictionary of representations extracted by extract_representations
        output_dir: Directory to save analysis results
        
    Returns:
        metrics: Dictionary of similarity metrics
    """
    if output_dir is None:
        output_dir = 'representation_analysis'
        
    os.makedirs(output_dir, exist_ok=True)
    
    metrics = {}
    
    # Compute average representation at each level
    avg_local = np.mean([r.mean(axis=0) for r in representations['local']], axis=0)
    avg_intermediate = np.mean([r.mean(axis=0) for r in representations['intermediate']], axis=0)
    avg_global = np.mean([r.mean(axis=0) for r in representations['global']], axis=0)
    
    # Compute correlations between levels
    corr_local_inter = pearsonr(avg_local, avg_intermediate)[0]
    corr_local_global = pearsonr(avg_local, avg_global)[0]
    corr_inter_global = pearsonr(avg_intermediate, avg_global)[0]
    
    metrics['correlations'] = {
        'local_intermediate': corr_local_inter,
        'local_global': corr_local_global,
        'intermediate_global': corr_inter_global
    }
    
    # Plot correlation matrix
    plt.figure(figsize=(8, 6))
    corr_matrix = np.array([
        [1.0, corr_local_inter, corr_local_global],
        [corr_local_inter, 1.0, corr_inter_global],
        [corr_local_global, corr_inter_global, 1.0]
    ])
    
    plt.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
    plt.colorbar()
    
    # Add labels
    labels = ['Local', 'Intermediate', 'Global']
    plt.xticks(np.arange(len(labels)), labels)
    plt.yticks(np.arange(len(labels)), labels)
    
    # Add correlation values as text
    for i in range(3):
        for j in range(3):
            plt.text(j, i, f'{corr_matrix[i, j]:.2f}', 
                    ha='center', va='center', color='black')
    
    plt.title('Correlation between Hierarchical Representations')
    
    # Save figure
    output_path = os.path.join(output_dir, 'representation_correlation.png')
    plt.savefig(output_path)
    plt.close()
    
    # Compute t-SNE visualization of global representations
    if len(representations['global']) >= 3:  # Need at least 3 samples for t-SNE
        global_reprs = np.array([r.mean(axis=0) for r in representations['global']])
        
        # Apply t-SNE
        tsne = TSNE(n_components=2, random_state=42)
        global_tsne = tsne.fit_transform(global_reprs)
        
        # Plot t-SNE
        plt.figure(figsize=(10, 8))
        plt.scatter(global_tsne[:, 0], global_tsne[:, 1], alpha=0.7)
        
        # Add sample IDs as labels
        for i, sample_id in enumerate(representations['ids']):
            plt.annotate(sample_id, (global_tsne[i, 0], global_tsne[i, 1]), fontsize=8)
        
        plt.title('t-SNE of Global Representations')
        plt.xlabel('t-SNE 1')
        plt.ylabel('t-SNE 2')
        
        # Save figure
        output_path = os.path.join(output_dir, 'global_tsne.png')
        plt.savefig(output_path)
        plt.close()
    
    # Log results
    logger.info(f"Representation analysis complete.")
    logger.info(f"Correlations: {metrics['correlations']}")
    
    return metrics


def analyze_biological_properties(representations, annotations_file=None, output_dir=None):
    """
    Analyze how well the model captures biological properties
    
    Args:
        representations: Dictionary of representations extracted by extract_representations
        annotations_file: Path to file with biological annotations (GFF or similar)
        output_dir: Directory to save analysis results
        
    Returns:
        metrics: Dictionary of biological property metrics
    """
    if output_dir is None:
        output_dir = 'biological_analysis'
        
    os.makedirs(output_dir, exist_ok=True)
    
    metrics = {}
    
    # Basic analysis without annotations
    avg_repr_local = np.mean([r.mean(axis=0) for r in representations['local']], axis=0)
    avg_repr_global = np.mean([r.mean(axis=0) for r in representations['global']], axis=0)
    
    # Compute variance explained by PCA
    from sklearn.decomposition import PCA
    
    # Combine all local representations
    all_local_reprs = np.vstack([r for r in representations['local']])
    
    # Apply PCA
    pca = PCA()
    pca.fit(all_local_reprs)
    
    # Compute cumulative explained variance
    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
    
    # Plot cumulative explained variance
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance)
    plt.axhline(y=0.9, color='r', linestyle='--', label='90% explained variance')
    plt.title('Cumulative Explained Variance by PCA Components')
    plt.xlabel('Number of Components')
    plt.ylabel('Cumulative Explained Variance')
    plt.legend()
    
    # Save figure
    output_path = os.path.join(output_dir, 'pca_variance.png')
    plt.savefig(output_path)
    plt.close()
    
    # Find how many components needed for 90% variance
    components_90pct = np.argmax(cumulative_variance >= 0.9) + 1
    metrics['pca_components_90pct'] = components_90pct
    
    # If annotations are provided, perform more in-depth analysis
    if annotations_file and os.path.exists(annotations_file):
        # This would be implemented for specific annotation formats
        # like GFF3, BED, etc.
        logger.info(f"Annotation-based analysis not yet implemented")
        
    # Log results
    logger.info(f"Biological analysis complete.")
    logger.info(f"PCA components for 90% variance: {components_90pct}")
    
    return metrics
