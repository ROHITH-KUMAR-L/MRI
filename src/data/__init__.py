"""
Data processing modules for EEG data loading, preprocessing, and scalogram generation.
"""

from .eeg_loader import (
    load_participants_tsv,
    get_subject_paths,
    load_eeg_data,
    validate_dataset,
    get_subject_info,
    compute_class_weights,
    list_all_eeg_files,
    get_dataset_info,
)
from .preprocessing import (
    bandpass_filter,
    apply_notch_filter,
    apply_zscore_normalization,
    segment_eeg,
    reject_artifacts_amplitude,
    preprocess_pipeline,
    full_preprocessing_pipeline,
    EEGPreprocessor,
)
from .scalogram import (
    compute_cwt,
    normalize_scalogram,
    scalogram_to_rgb,
    save_scalogram,
    process_segment_to_scalogram,
)
from .dataset import (
    EEGScalogramDataset,
    get_class_weights,
    create_dataloaders,
)
from .augmentation import (
    add_gaussian_noise,
    time_warping,
    channel_dropout,
    apply_raw_augmentations,
    get_train_transforms,
    get_val_transforms,
)

__all__ = [
    # eeg_loader
    'load_participants_tsv', 'get_subject_paths', 'load_eeg_data',
    'validate_dataset', 'get_subject_info', 'compute_class_weights',
    'list_all_eeg_files', 'get_dataset_info',
    # preprocessing
    'bandpass_filter', 'apply_notch_filter', 'apply_zscore_normalization',
    'segment_eeg', 'reject_artifacts_amplitude', 'preprocess_pipeline',
    'full_preprocessing_pipeline', 'EEGPreprocessor',
    # scalogram
    'compute_cwt', 'normalize_scalogram', 'scalogram_to_rgb',
    'save_scalogram', 'process_segment_to_scalogram',
    # dataset
    'EEGScalogramDataset', 'get_class_weights', 'create_dataloaders',
    # augmentation
    'add_gaussian_noise', 'time_warping', 'channel_dropout',
    'apply_raw_augmentations', 'get_train_transforms', 'get_val_transforms',
]
