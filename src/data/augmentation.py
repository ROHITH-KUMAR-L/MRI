"""
Data Augmentation for EEG Signals and CWT Scalograms.
Provides functions for raw EEG signal augmentation and PyTorch transforms for scalogram images.
"""

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

# Project imports
from src.config import augmentation_config


# =============================================================================
# Raw EEG Signal Augmentations (Applied before CWT)
# =============================================================================

def add_gaussian_noise(segment: np.ndarray, snr_db: float = 30.0) -> np.ndarray:
    """
    Inject Gaussian noise to the EEG segment based on target Signal-to-Noise Ratio (SNR).
    
    Args:
        segment: numpy array of shape (n_channels, n_times)
        snr_db: Target SNR in decibels
        
    Returns:
        Augmented numpy array of shape (n_channels, n_times)
    """
    augmented = np.copy(segment)
    for c in range(segment.shape[0]):
        signal = segment[c]
        signal_power = np.mean(signal ** 2)
        if signal_power == 0:
            continue
        
        # Calculate noise power based on SNR
        noise_power = signal_power / (10 ** (snr_db / 10.0))
        noise = np.random.normal(0, np.sqrt(noise_power), size=signal.shape)
        augmented[c] = signal + noise
        
    return augmented


def time_warping(segment: np.ndarray, warp_factor: float = 0.9) -> np.ndarray:
    """
    Stretch or compress the EEG segment along the time axis using linear interpolation.
    
    Args:
        segment: numpy array of shape (n_channels, n_times)
        warp_factor: Speed/warping factor (e.g., 0.9 for stretch, 1.1 for compress)
        
    Returns:
        Augmented numpy array of shape (n_channels, n_times)
    """
    n_channels, n_times = segment.shape
    new_n_times = int(n_times * warp_factor)
    
    augmented = np.zeros((n_channels, n_times))
    orig_steps = np.arange(n_times)
    new_steps = np.linspace(0, n_times - 1, new_n_times)
    
    for c in range(n_channels):
        warped_signal = np.interp(orig_steps, new_steps, segment[c][:new_n_times] if warp_factor <= 1.0 else np.pad(segment[c], (0, new_n_times - n_times))[:new_n_times])
        augmented[c] = warped_signal
        
    return augmented


def channel_dropout(segment: np.ndarray, drop_prob: float = 0.1) -> np.ndarray:
    """
    Randomly zero out whole channels in the segment to prevent model over-reliance on specific channels.
    
    Args:
        segment: numpy array of shape (n_channels, n_times)
        drop_prob: Probability of dropping a channel
        
    Returns:
        Augmented numpy array of shape (n_channels, n_times)
    """
    n_channels, n_times = segment.shape
    augmented = np.copy(segment)
    
    # Generate dropout mask (at least one channel should remain active)
    mask = np.random.rand(n_channels) > drop_prob
    if not np.any(mask):
        # Keep at least a random channel
        mask[np.random.randint(n_channels)] = True
        
    augmented[~mask, :] = 0.0
    return augmented


def apply_raw_augmentations(segment: np.ndarray) -> np.ndarray:
    """
    Apply a random combination of raw signal level augmentations.
    
    Args:
        segment: numpy array of shape (n_channels, n_times)
        
    Returns:
        Augmented numpy array of shape (n_channels, n_times)
    """
    # 50% chance of adding noise
    if np.random.rand() > 0.5:
        snr = np.random.uniform(
            augmentation_config.gaussian_noise_snr_db[0],
            augmentation_config.gaussian_noise_snr_db[1]
        )
        segment = add_gaussian_noise(segment, snr_db=snr)
        
    # 30% chance of time warping
    if np.random.rand() > 0.7:
        factor = np.random.uniform(0.9, 1.1)
        segment = time_warping(segment, warp_factor=factor)
        
    # 30% chance of channel dropout
    if np.random.rand() > 0.7:
        segment = channel_dropout(segment, drop_prob=0.1)
        
    return segment


# =============================================================================
# Image-Level Augmentations (Applied to pre-computed Scalograms)
# =============================================================================

def get_train_transforms() -> T.Compose:
    """
    Get image transformations for training datasets.

    Returns:
        torchvision Compose transforms
    """
    return T.Compose([
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.3),
        T.RandomRotation(degrees=20),
        T.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.15),
        T.RandomGrayscale(p=0.1),
        T.GaussianBlur(kernel_size=3, sigma=(0.1, 0.5)),
        T.ToTensor(),
        T.Normalize(
            mean=augmentation_config.normalize_mean,
            std=augmentation_config.normalize_std
        ),
        T.RandomErasing(p=0.2, scale=(0.02, 0.1)),
    ])


def get_val_transforms() -> T.Compose:
    """
    Get image transformations for validation/testing datasets.
    
    Returns:
        torchvision Compose transforms
    """
    return T.Compose([
        T.ToTensor(),
        T.Normalize(
            mean=augmentation_config.normalize_mean,
            std=augmentation_config.normalize_std
        )
    ])
