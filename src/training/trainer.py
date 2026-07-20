"""
Trainer class for model training.
Supports AMP (Automatic Mixed Precision), gradient accumulation, metrics tracking, and early stopping.
"""

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

# Project imports
from src.config import CHECKPOINTS_DIR
from src.training.metrics import compute_metrics
from src.utils.logging import get_logger, MetricTracker

logger = get_logger('trainer')


class Trainer:
    """Trainer class for AlzheimerNet training."""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: str = 'cuda',
        use_amp: bool = True,
        gradient_accumulation_steps: int = 1,
        checkpoint_dir: Optional[Path] = None
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.use_amp = use_amp
        self.grad_accumulation = gradient_accumulation_steps
        self.checkpoint_dir = checkpoint_dir or CHECKPOINTS_DIR
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # AMP Scaler
        self.scaler = torch.amp.GradScaler('cuda') if (use_amp and device == 'cuda') else None
        
        logger.info(f"Trainer initialized on device {device} (AMP={use_amp}, Gradient Accumulation={gradient_accumulation_steps})")

    def train_epoch(self, epoch: int) -> Tuple[float, Dict[str, float]]:
        """Run one training epoch."""
        self.model.train()
        tracker = MetricTracker(['loss'])
        
        all_preds = []
        all_labels = []
        
        self.optimizer.zero_grad()
        
        # Progress bar
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch:03d} [Train]")
        
        for step, (images, labels) in enumerate(pbar):
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            
            # Forward pass with AMP if enabled
            if self.scaler:
                with torch.amp.autocast('cuda'):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                    # Normalize loss for gradient accumulation
                    loss = loss / self.grad_accumulation
                    
                # Backward pass
                self.scaler.scale(loss).backward()
                
                # Optimizer step (respecting gradient accumulation)
                if (step + 1) % self.grad_accumulation == 0:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss = loss / self.grad_accumulation
                loss.backward()
                
                if (step + 1) % self.grad_accumulation == 0:
                    self.optimizer.step()
                    self.optimizer.zero_grad()
            
            # Un-normalize loss for tracking
            batch_loss = loss.item() * self.grad_accumulation
            tracker.update({'loss': batch_loss})
            
            # Track predictions
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            
            # Update progress bar
            pbar.set_postfix({'loss': f"{tracker.get_average('loss'):.4f}"})
            
        # Compute metrics
        epoch_loss = tracker.get_average('loss')
        epoch_metrics = compute_metrics(np.array(all_preds), np.array(all_labels))
        
        return epoch_loss, epoch_metrics

    @torch.no_grad()
    def validate(self) -> Tuple[float, Dict[str, float], np.ndarray, np.ndarray]:
        """Run validation loop."""
        self.model.eval()
        tracker = MetricTracker(['loss'])
        
        all_preds = []
        all_labels = []
        
        for images, labels in self.val_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            
            if self.scaler:
                with torch.amp.autocast('cuda'):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
            tracker.update({'loss': loss.item()})
            
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            
        val_loss = tracker.get_average('loss')
        val_preds_arr = np.array(all_preds)
        val_labels_arr = np.array(all_labels)
        val_metrics = compute_metrics(val_preds_arr, val_labels_arr)
        
        return val_loss, val_metrics, val_preds_arr, val_labels_arr

    def train(
        self,
        num_epochs: int = 100,
        early_stopping_patience: int = 15,
        checkpoint_name: str = 'best_model.pth'
    ) -> Dict[str, List[float]]:
        """Run complete training process."""
        history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': [], 'val_f1': []
        }
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        logger.info(f"Starting training for {num_epochs} epochs...")
        
        for epoch in range(1, num_epochs + 1):
            start_time = time.time()
            
            # Train
            train_loss, train_metrics = self.train_epoch(epoch)
            
            # Validate
            val_loss, val_metrics, _, _ = self.validate()
            
            # Update scheduler
            if self.scheduler:
                # If CosineAnnealing or step scheduler
                self.scheduler.step()
                
            epoch_duration = time.time() - start_time
            
            # Save history
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_metrics['accuracy'])
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_metrics['accuracy'])
            history['val_f1'].append(val_metrics['f1_macro'])
            
            # Log epoch summary
            logger.info(
                f"Epoch {epoch:03d}/{num_epochs:03d} | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_metrics['accuracy']:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_metrics['accuracy']:.4f} | "
                f"Val F1 (Macro): {val_metrics['f1_macro']:.4f} | "
                f"Duration: {epoch_duration:.2f}s"
            )
            
            # Early stopping and checkpointing
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                self.save_checkpoint(self.checkpoint_dir / checkpoint_name, epoch, val_loss)
                logger.info(f"  [SAVED] New best validation loss: {val_loss:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    logger.info(f"Early stopping triggered after {epoch} epochs (no improvement in {early_stopping_patience} epochs).")
                    break
                    
        return history

    def save_checkpoint(self, path: Union[str, Path], epoch: int, val_loss: float):
        """Save a model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss
        }
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: Union[str, Path]):
        """Load a model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if self.scheduler and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        logger.info(f"Loaded checkpoint from {path} (Epoch {checkpoint['epoch']}, Val Loss: {checkpoint['val_loss']:.4f})")
        return checkpoint['epoch'], checkpoint['val_loss']
