"""
Training utilities for hierarchical genome language model.
"""

import os
import logging
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score

from hglm.data.dataset import GenomicHDF5Dataset, create_data_loaders, analyze_token_distribution
from hglm.models.hierarchical import HierarchicalGenomeModel

logger = logging.getLogger(__name__)


class HierarchicalTrainer:
    """
    Trainer class for hierarchical pre-training
    """
    def __init__(
        self,
        model=None,
        train_dataset=None,
        val_dataset=None,
        train_dataloader=None,
        val_dataloader=None,
        hdf5_path=None,
        output_dir="output",
        batch_size=8,
        learning_rate=5e-5,
        num_epochs=10,
        vocab_size=None,
        embedding_dim=256,
        use_hierarchical_masking=True,
        num_workers=0,
        device=None,
        gradient_accumulation_steps=1,
        logging_steps=10,
        evaluation_steps=100,
        checkpoint_steps=500,
        random_seed=42
    ):
        """
        Initialize trainer with options for creating dataset, model and dataloaders
        
        Args:
            model: Pre-constructed model (optional)
            train_dataset: Pre-constructed training dataset (optional)
            val_dataset: Pre-constructed validation dataset (optional)
            train_dataloader: Pre-constructed training dataloader (optional)
            val_dataloader: Pre-constructed validation dataloader (optional)
            hdf5_path: Path to HDF5 file (required if train_dataset not provided)
            output_dir: Directory to save checkpoints and logs
            batch_size: Batch size for training
            learning_rate: Learning rate
            num_epochs: Number of training epochs
            vocab_size: Size of vocabulary (determined from data if None)
            embedding_dim: Dimension of embeddings
            use_hierarchical_masking: Whether to use hierarchical masking
            num_workers: Number of dataloader workers (0 for debugging)
            device: Device to train on (defaults to GPU if available)
            gradient_accumulation_steps: Number of steps for gradient accumulation
            logging_steps: Number of steps between logging
            evaluation_steps: Number of steps between evaluations
            checkpoint_steps: Number of steps between checkpoints
            random_seed: Random seed for reproducibility
        """
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
            
        logger.info(f"Using device: {self.device}")
        
        # Set random seed
        torch.manual_seed(random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(random_seed)
            
        # Create output directories
        self.output_dir = output_dir
        self.checkpoint_dir = os.path.join(output_dir, 'checkpoints')
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        # Setup dataloaders if needed
        self.batch_size = batch_size
        self.num_workers = num_workers
        
        if train_dataloader is None and train_dataset is not None:
            self.train_dataloader = DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=True
            )
            self.max_token_id = getattr(train_dataset, 'max_token_id', 100)
        elif train_dataloader is not None:
            self.train_dataloader = train_dataloader
            self.max_token_id = 100  # Default if not provided
        elif hdf5_path is not None:
            # Create dataloaders from HDF5 file
            logger.info(f"Creating dataloaders from HDF5 file: {hdf5_path}")
            self.train_dataloader, self.val_dataloader, self.max_token_id = create_data_loaders(
                hdf5_path=hdf5_path,
                batch_size=batch_size,
                num_workers=num_workers,
                use_hierarchical_masking=use_hierarchical_masking,
                random_seed=random_seed
            )
        else:
            raise ValueError("Must provide either train_dataset, train_dataloader, or hdf5_path")
            
        if val_dataloader is None and val_dataset is not None:
            self.val_dataloader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True
            )
        elif val_dataloader is not None:
            self.val_dataloader = val_dataloader
        
        # Setup model if needed
        if model is None:
            # Determine vocab_size if not provided
            if vocab_size is None:
                if hdf5_path is not None:
                    # Analyze token distribution
                    logger.info("Analyzing token distribution to determine vocab_size")
                    token_analysis = analyze_token_distribution(hdf5_path)
                    if token_analysis:
                        vocab_size = token_analysis['recommended_vocab_size']
                        logger.info(f"Setting vocab_size to {vocab_size} based on token analysis")
                    else:
                        vocab_size = max(256, self.max_token_id + 1)
                        logger.warning(f"Could not analyze token distribution. Setting vocab_size to {vocab_size}")
                else:
                    vocab_size = max(256, self.max_token_id + 1)
                    logger.info(f"Setting vocab_size to {vocab_size}")
            
            # Create model
            logger.info(f"Creating model with vocab_size={vocab_size}, embedding_dim={embedding_dim}")
            self.model = HierarchicalGenomeModel(
                vocab_size=vocab_size,
                embedding_dim=embedding_dim
            )
        else:
            self.model = model
            
        # Move model to device
        self.model.to(self.device)
        
        # Setup optimizer and scheduler
        self.learning_rate = learning_rate
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        total_steps = len(self.train_dataloader) * num_epochs
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=total_steps)
        
        # Training settings
        self.num_epochs = num_epochs
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.logging_steps = logging_steps
        self.evaluation_steps = evaluation_steps
        self.checkpoint_steps = checkpoint_steps
        
        # Metrics tracking
        self.training_stats = {
            'train_loss': [],
            'val_loss': [],
            'accuracy': [],
            'precision': [],
            'recall': []
        }
        
    def train(self):
        """
        Main training loop
        """
        logger.info(f"Starting training on device: {self.device}")
        logger.info(f"Training for {self.num_epochs} epochs with batch size {self.batch_size}")
        
        global_step = 0
        best_val_loss = float('inf')
        
        for epoch in range(self.num_epochs):
            # Training
            self.model.train()
            epoch_loss = 0
            
            progress_bar = tqdm(
                enumerate(self.train_dataloader), 
                total=len(self.train_dataloader),
                desc=f"Epoch {epoch+1}/{self.num_epochs}"
            )
            
            for step, batch in progress_bar:
                try:
                    # Move batch to device
                    input_ids = batch['input_ids'].to(self.device)
                    masked_input_ids = batch['masked_input_ids'].to(self.device)
                    attention_mask = batch['attention_mask'].to(self.device)
                    labels = batch['labels'].to(self.device)
                    
                    # Forward pass
                    outputs = self.model(
                        input_ids=input_ids,
                        masked_input_ids=masked_input_ids,
                        attention_mask=attention_mask,
                        labels=labels
                    )
                    
                    loss = outputs['loss']
                    
                    # Normalize loss for gradient accumulation
                    loss = loss / self.gradient_accumulation_steps
                    
                    # Backward pass
                    loss.backward()
                    
                    # Update weights if gradient accumulation steps reached
                    if (step + 1) % self.gradient_accumulation_steps == 0:
                        self.optimizer.step()
                        self.scheduler.step()
                        self.optimizer.zero_grad()
                    
                    # Update metrics
                    epoch_loss += loss.item() * self.gradient_accumulation_steps
                    
                    # Update progress bar
                    progress_bar.set_postfix({
                        'loss': epoch_loss / (step + 1),
                        'lr': self.optimizer.param_groups[0]['lr']
                    })
                    
                    # Logging
                    if global_step % self.logging_steps == 0:
                        logger.info(
                            f"Epoch: {epoch+1}/{self.num_epochs}, "
                            f"Step: {global_step}, "
                            f"Loss: {epoch_loss / (step + 1):.4f}, "
                            f"LR: {self.optimizer.param_groups[0]['lr']:.8f}"
                        )
                    
                    # Evaluation
                    if self.val_dataloader and global_step % self.evaluation_steps == 0:
                        val_metrics = self.evaluate()
                        
                        # Log validation metrics
                        logger.info(
                            f"Validation - Loss: {val_metrics['loss']:.4f}, "
                            f"Accuracy: {val_metrics['accuracy']:.4f}, "
                            f"Precision: {val_metrics['precision']:.4f}, "
                            f"Recall: {val_metrics['recall']:.4f}"
                        )
                        
                        # Save best model
                        if val_metrics['loss'] < best_val_loss:
                            best_val_loss = val_metrics['loss']
                            self.save_checkpoint(f"best_model.pt")
                            logger.info(f"New best model saved with loss: {best_val_loss:.4f}")
                            
                        # Update training stats
                        self.training_stats['val_loss'].append(val_metrics['loss'])
                        self.training_stats['accuracy'].append(val_metrics['accuracy'])
                        self.training_stats['precision'].append(val_metrics['precision'])
                        self.training_stats['recall'].append(val_metrics['recall'])
                    
                    # Save checkpoint
                    if global_step % self.checkpoint_steps == 0:
                        self.save_checkpoint(f"checkpoint-{global_step}.pt")
                    
                    global_step += 1
                    
                except Exception as e:
                    logger.error(f"Error in batch {step}: {e}")
                    import traceback
                    logger.error(traceback.format_exc())
                    logger.error(f"Skipping batch and continuing training...")
                    continue
            
            # Epoch finished
            avg_epoch_loss = epoch_loss / len(self.train_dataloader)
            logger.info(f"Epoch {epoch+1}/{self.num_epochs} finished. Avg loss: {avg_epoch_loss:.4f}")
            
            # Update training stats
            self.training_stats['train_loss'].append(avg_epoch_loss)
            
            # Save epoch checkpoint
            self.save_checkpoint(f"epoch-{epoch+1}.pt")
            
            # Plot training stats
            self.plot_training_stats()
            
        logger.info("Training completed!")
        
        # Save final model
        self.save_checkpoint("final_model.pt")
        
        return self.model
    
    def evaluate(self):
        """
        Evaluate the model on validation set
        
        Returns:
            dict with evaluation metrics
        """
        self.model.eval()
        val_loss = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(self.val_dataloader, desc="Evaluating"):
                try:
                    # Move batch to device
                    input_ids = batch['input_ids'].to(self.device)
                    masked_input_ids = batch['masked_input_ids'].to(self.device)
                    attention_mask = batch['attention_mask'].to(self.device)
                    labels = batch['labels'].to(self.device)
                    
                    # Forward pass
                    outputs = self.model(
                        input_ids=input_ids,
                        masked_input_ids=masked_input_ids,
                        attention_mask=attention_mask,
                        labels=labels
                    )
                    
                    loss = outputs['loss']
                    val_loss += loss.item()
                    
                    # Get predictions
                    logits = outputs['combined_logits']
                    preds = torch.argmax(logits, dim=-1)
                    
                    # Collect predictions and labels for non-masked tokens
                    for i in range(len(labels)):
                        for j in range(len(labels[i])):
                            if labels[i][j] != -100:  # Only consider masked tokens
                                all_preds.append(preds[i][j].item())
                                all_labels.append(labels[i][j].item())
                                
                except Exception as e:
                    logger.error(f"Error in evaluation batch: {e}")
                    logger.error(f"Skipping batch and continuing evaluation...")
                    continue
        
        # Calculate metrics
        if all_preds and all_labels:
            accuracy = accuracy_score(all_labels, all_preds)
            precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
            recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
        else:
            logger.warning("No valid predictions to evaluate. Using default metrics.")
            accuracy = 0.0
            precision = 0.0
            recall = 0.0
        
        avg_val_loss = val_loss / max(1, len(self.val_dataloader))
        
        return {
            'loss': avg_val_loss,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall
        }
    
    def save_checkpoint(self, filename):
        """
        Save model checkpoint
        
        Args:
            filename: Name of checkpoint file
        """
        checkpoint_path = os.path.join(self.checkpoint_dir, filename)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'training_stats': self.training_stats,
            'vocab_size': self.model.vocab_size,
            'embedding_dim': self.model.embedding_dim
        }, checkpoint_path)
        
        logger.info(f"Checkpoint saved to {checkpoint_path}")
    
    def load_checkpoint(self, filename):
        """
        Load model checkpoint
        
        Args:
            filename: Name of checkpoint file
        """
        checkpoint_path = os.path.join(self.checkpoint_dir, filename)
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if 'scheduler_state_dict' in checkpoint:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            if 'training_stats' in checkpoint:
                self.training_stats = checkpoint['training_stats']
                
            logger.info(f"Checkpoint loaded from {checkpoint_path}")
        else:
            logger.warning(f"Checkpoint not found at {checkpoint_path}")
    
    def plot_training_stats(self):
        """
        Plot training statistics
        
        Saves plots to the output directory
        """
        plt.figure(figsize=(12, 8))
        
        # Plot training and validation loss
        plt.subplot(2, 2, 1)
        plt.plot(self.training_stats['train_loss'], label='Train Loss')
        if self.training_stats['val_loss']:
            plt.plot(self.training_stats['val_loss'], label='Val Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()
        
        # Plot accuracy
        if self.training_stats['accuracy']:
            plt.subplot(2, 2, 2)
            plt.plot(self.training_stats['accuracy'])
            plt.xlabel('Evaluation Steps')
            plt.ylabel('Accuracy')
            plt.title('Validation Accuracy')
            
        # Plot precision
        if self.training_stats['precision']:
            plt.subplot(2, 2, 3)
            plt.plot(self.training_stats['precision'])
            plt.xlabel('Evaluation Steps')
            plt.ylabel('Precision')
            plt.title('Validation Precision')
            
        # Plot recall
        if self.training_stats['recall']:
            plt.subplot(2, 2, 4)
            plt.plot(self.training_stats['recall'])
            plt.xlabel('Evaluation Steps')
            plt.ylabel('Recall')
            plt.title('Validation Recall')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'training_stats.png'))
        plt.close()
