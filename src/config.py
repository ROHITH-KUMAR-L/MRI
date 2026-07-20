"""
Configuration and hyperparameters for Alzheimer's Disease Classification project.
All settings are centralized here for easy modification and reproducibility.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
import json

# =============================================================================
# Project Paths
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "dataset"
DERIVATIVES_DIR = DATA_ROOT / "derivatives"
PARTICIPANTS_FILE = DATA_ROOT / "participants.tsv"

# Output directories
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SCALOGRAMS_DIR = OUTPUTS_DIR / "scalograms"
CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints"
LOGS_DIR = OUTPUTS_DIR / "logs"
RESULTS_DIR = OUTPUTS_DIR / "results"

# Source directories
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
APP_DIR = PROJECT_ROOT / "app"

# =============================================================================
# EEG Processing Configuration
# =============================================================================
@dataclass
class EEGConfig:
    """Configuration for EEG data processing."""
    # EEG parameters
    n_channels: int = 19  # Standard 10-20 montage
    sfreq: float = 500.0  # Sampling frequency (Hz)
    
    # Preprocessing parameters
    bandpass_low: float = 0.5  # Hz
    bandpass_high: float = 45.0  # Hz
    notch_freq: float = 50.0  # Power line frequency (Hz)
    
    # Segmentation parameters
    window_size: float = 5.0  # seconds
    window_overlap: float = 0.0  # seconds (no overlap initially)
    
    # Standard 10-20 channel names
    channel_names: List[str] = field(default_factory=lambda: [
        'Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2',
        'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'Fz', 'Cz', 'Pz'
    ])
    
    # CWT parameters
    cwt_fmin: float = 0.5  # Minimum frequency for CWT
    cwt_fmax: float = 45.0  # Maximum frequency for CWT
    cwt_n_freqs: int = 22  # Number of frequency bins (22 sufficient for 224px image)
    wavelet: str = 'morlet'  # Wavelet type
    
    # Scalogram image parameters
    scalogram_size: Tuple[int, int] = (224, 224)  # Image size (H, W)


# =============================================================================
# Model Configuration
# =============================================================================
@dataclass
class ModelConfig:
    """Configuration for the hybrid model architecture."""
    # Backbone
    backbone_name: str = 'efficientnet_b3'
    pretrained: bool = True
    feature_dim: int = 1536  # EfficientNet-B3 output features
    
    # CBAM parameters
    cbam_reduction_ratio: int = 16
    
    # Transformer parameters
    num_heads: int = 12
    num_layers: int = 4
    mlp_ratio: float = 4.0
    dropout: float = 0.3

    # Classification head
    num_classes: int = 3  # AD, FTD, CN
    classifier_dropout: float = 0.6
    
    # Class names
    class_names: List[str] = field(default_factory=lambda: ['AD', 'FTD', 'CN'])
    class_labels: Dict[str, int] = field(default_factory=lambda: {'A': 0, 'F': 1, 'C': 2})


# =============================================================================
# Training Configuration
# =============================================================================
@dataclass
class TrainingConfig:
    """Configuration for model training."""
    # Hardware
    device: str = 'cuda'
    use_amp: bool = True  # Mixed precision training
    num_workers: int = 4
    pin_memory: bool = True
    
    # Batch settings
    batch_size: int = 16  # Optimized for RTX 3050 6GB
    gradient_accumulation_steps: int = 2  # Effective batch size = 32
    
    # Optimizer
    optimizer: str = 'adamw'
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.999)
    
    # Scheduler
    scheduler: str = 'cosine'
    warmup_epochs: int = 5
    min_lr: float = 1e-6
    
    # Training loop
    num_epochs: int = 100
    early_stopping_patience: int = 15
    
    # Data split
    val_split: float = 0.2
    test_split: float = 0.0  # Using hold-out validation
    
    # Cross-validation
    n_folds: int = 5
    random_state: int = 42
    
    # Class weights (computed from dataset: AD: 36, CN: 29, FTD: 23)
    class_weights: Dict[str, float] = field(default_factory=lambda: {
        'AD': 1.0,      # 36 subjects - majority class
        'CN': 1.24,     # 29 subjects
        'FTD': 1.57     # 23 subjects - minority class
    })
    
    # Label smoothing
    label_smoothing: float = 0.1


# =============================================================================
# Data Augmentation Configuration
# =============================================================================
@dataclass
class AugmentationConfig:
    """Configuration for data augmentation."""
    # Training augmentations
    horizontal_flip_prob: float = 0.5
    rotation_degrees: int = 15
    color_jitter_brightness: float = 0.2
    color_jitter_contrast: float = 0.2
    color_jitter_saturation: float = 0.2
    color_jitter_hue: float = 0.1
    
    # Noise injection (for minority class augmentation)
    gaussian_noise_snr_db: Tuple[float, float] = (20, 40)  # SNR range in dB
    
    # Normalization (ImageNet stats)
    normalize_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    normalize_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)


# =============================================================================
# Logging Configuration
# =============================================================================
@dataclass
class LoggingConfig:
    """Configuration for logging and monitoring."""
    log_level: str = 'INFO'
    log_format: str = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    log_file: str = 'training.log'
    save_frequency: int = 5  # Save checkpoint every N epochs
    log_frequency: int = 10  # Log metrics every N batches


# =============================================================================
# Global Configuration Instance
# =============================================================================
eeg_config = EEGConfig()
model_config = ModelConfig()
training_config = TrainingConfig()
augmentation_config = AugmentationConfig()
logging_config = LoggingConfig()


# =============================================================================
# Utility Functions
# =============================================================================
def ensure_directories():
    """Create all required directories if they don't exist."""
    directories = [
        OUTPUTS_DIR, SCALOGRAMS_DIR, CHECKPOINTS_DIR, 
        LOGS_DIR, RESULTS_DIR,
        SCALOGRAMS_DIR / 'AD',
        SCALOGRAMS_DIR / 'FTD',
        SCALOGRAMS_DIR / 'CN',
    ]
    for d in directories:
        d.mkdir(parents=True, exist_ok=True)


def get_device():
    """Get the available device (CUDA if available, else CPU)."""
    import torch
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        device = torch.device('cpu')
        print("CUDA not available, using CPU")
    return device


def print_config():
    """Print all configuration settings."""
    print("=" * 60)
    print("EEG Configuration:")
    print(f"  Channels: {eeg_config.n_channels}")
    print(f"  Sampling freq: {eeg_config.sfreq} Hz")
    print(f"  Bandpass: {eeg_config.bandpass_low}-{eeg_config.bandpass_high} Hz")
    print(f"  Window size: {eeg_config.window_size}s")
    
    print("\nModel Configuration:")
    print(f"  Backbone: {model_config.backbone_name}")
    print(f"  Pretrained: {model_config.pretrained}")
    print(f"  Feature dim: {model_config.feature_dim}")
    print(f"  Transformer: {model_config.num_layers} layers, {model_config.num_heads} heads")
    print(f"  Classes: {model_config.class_names}")
    
    print("\nTraining Configuration:")
    print(f"  Batch size: {training_config.batch_size}")
    print(f"  Learning rate: {training_config.learning_rate}")
    print(f"  Epochs: {training_config.num_epochs}")
    print(f"  AMP: {training_config.use_amp}")
    print("=" * 60)


def save_config(filepath: Path):
    """Save configuration to a JSON file."""
    config_dict = {
        'eeg': {
            'n_channels': eeg_config.n_channels,
            'sfreq': eeg_config.sfreq,
            'bandpass_low': eeg_config.bandpass_low,
            'bandpass_high': eeg_config.bandpass_high,
            'window_size': eeg_config.window_size,
        },
        'model': {
            'backbone_name': model_config.backbone_name,
            'num_classes': model_config.num_classes,
            'num_heads': model_config.num_heads,
            'num_layers': model_config.num_layers,
        },
        'training': {
            'batch_size': training_config.batch_size,
            'learning_rate': training_config.learning_rate,
            'num_epochs': training_config.num_epochs,
            'class_weights': training_config.class_weights,
        }
    }
    with open(filepath, 'w') as f:
        json.dump(config_dict, f, indent=2)


if __name__ == '__main__':
    # Test configuration
    ensure_directories()
    print_config()
    get_device()
