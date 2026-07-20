"""
PyTorch Dataset and DataLoader construction for EEG CWT Scalograms.
Provides EEGScalogramDataset class and utility functions for balanced training.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
from typing import Tuple, List, Optional, Union

import torch
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler, WeightedRandomSampler

# Project imports
from src.config import PROJECT_ROOT, OUTPUTS_DIR, training_config
from src.data.augmentation import get_train_transforms, get_val_transforms
from src.utils.logging import get_logger

logger = get_logger('dataset')


class EEGScalogramDataset(Dataset):
    """PyTorch Dataset for loading pre-computed EEG CWT Scalogram images."""
    
    def __init__(
        self,
        metadata_df: pd.DataFrame,
        root_dir: Optional[Path] = None,
        transform = None
    ):
        """
        Args:
            metadata_df: Pandas DataFrame containing columns: filepath, subject_id, label, group
            root_dir: Parent directory of scalogram filepaths (default: outputs directory)
            transform: Albumentations or torchvision transforms
        """
        self.metadata = metadata_df.reset_index(drop=True)
        self.root_dir = root_dir or OUTPUTS_DIR
        self.transform = transform
        
        logger.info(f"Initialized dataset with {len(self.metadata)} samples")
        logger.info(f"Class distribution: {self.metadata['group'].value_counts().to_dict()}")

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.metadata.iloc[idx]
        img_path = self.root_dir / row['filepath']
        
        # Load image in RGB mode
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            logger.error(f"Error loading image {img_path}: {e}")
            # Return dummy tensor in case of failure
            image = Image.new('RGB', (224, 224), color=0)
            
        label = int(row['label'])
        
        if self.transform:
            image = self.transform(image)
            
        return image, label


def get_class_weights(metadata_df: pd.DataFrame) -> torch.Tensor:
    """
    Calculate class weights based on the inverse class frequencies.
    Useful for class-weighted CrossEntropyLoss.
    
    Args:
        metadata_df: Metadata DataFrame containing labels
        
    Returns:
        Tensor of class weights
    """
    class_counts = metadata_df['label'].value_counts().sort_index().values
    total_samples = len(metadata_df)
    n_classes = len(class_counts)
    
    # Compute inverse frequency weights
    weights = total_samples / (n_classes * class_counts)
    
    # Normalize weights so that class 0 (AD) has weight 1.0
    weights = weights / weights[0]
    
    return torch.tensor(weights, dtype=torch.float32)


def create_dataloaders(
    metadata_df: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    batch_size: int = 16,
    num_workers: int = 4,
    pin_memory: bool = True,
    balance_classes: bool = True
) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation DataLoaders using specified split indices.
    Applies weighted random sampler to balance classes during training.
    
    Args:
        metadata_df: Master metadata DataFrame
        train_idx: Array of indices for the training set
        val_idx: Array of indices for the validation set
        batch_size: Loader batch size
        num_workers: Number of DataLoader subprocesses
        pin_memory: If true, pins memory for fast GPU transfer
        balance_classes: If True, uses WeightedRandomSampler for training set
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Split metadata
    train_metadata = metadata_df.iloc[train_idx].reset_index(drop=True)
    val_metadata = metadata_df.iloc[val_idx].reset_index(drop=True)
    
    # Create datasets
    train_dataset = EEGScalogramDataset(
        metadata_df=train_metadata,
        transform=get_train_transforms()
    )
    val_dataset = EEGScalogramDataset(
        metadata_df=val_metadata,
        transform=get_val_transforms()
    )
    
    # Setup sampler for training dataset (to address class imbalance)
    if balance_classes:
        labels = train_metadata['label'].values
        class_counts = np.bincount(labels)
        class_weights = 1.0 / class_counts
        sample_weights = class_weights[labels]
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
        shuffle = False
    else:
        sampler = None
        shuffle = True
        
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )
    
    logger.info(f"Created DataLoaders - Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    return train_loader, val_loader
