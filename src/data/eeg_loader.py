"""
EEG Data Loading Utilities
Handles loading participant metadata and EEG .set files using MNE-Python.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import logging

import pandas as pd
import numpy as np

# MNE for EEG processing
import mne
from mne.io import Raw

# Project imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.config import (
    DATA_ROOT, DERIVATIVES_DIR, PARTICIPANTS_FILE,
    eeg_config, model_config
)
from src.utils.logging import get_logger

logger = get_logger('eeg_loader')


def load_participants_tsv(
    filepath: Optional[Path] = None
) -> pd.DataFrame:
    """
    Load and parse participant metadata from participants.tsv.
    
    Args:
        filepath: Path to participants.tsv (default: uses config path)
        
    Returns:
        DataFrame with columns: participant_id, Gender, Age, Group, MMSE
    """
    if filepath is None:
        filepath = PARTICIPANTS_FILE
    
    logger.info(f"Loading participant metadata from {filepath}")
    
    # Read TSV file
    df = pd.read_csv(filepath, sep='\t')
    
    # Clean up any whitespace
    df['Group'] = df['Group'].str.strip()
    df['participant_id'] = df['participant_id'].str.strip()
    
    # Map group labels to standard names
    group_mapping = {
        'A': 'AD',      # Alzheimer's Disease
        'C': 'CN',      # Cognitively Normal
        'F': 'FTD'      # Frontotemporal Dementia
    }
    df['group_name'] = df['Group'].map(group_mapping)
    
    # Add numeric label
    label_mapping = {'AD': 0, 'FTD': 1, 'CN': 2}
    df['label'] = df['group_name'].map(label_mapping)
    
    logger.info(f"Loaded {len(df)} participants")
    logger.info(f"Group distribution: {df['group_name'].value_counts().to_dict()}")
    
    return df


def get_subject_paths(
    derivatives_dir: Optional[Path] = None,
    participants_df: Optional[pd.DataFrame] = None
) -> Dict[str, Path]:
    """
    Get paths to EEG files for each subject.
    
    Args:
        derivatives_dir: Path to derivatives directory
        participants_df: DataFrame with participant info (optional, loads if None)
        
    Returns:
        Dictionary mapping subject_id to EEG file path
    """
    if derivatives_dir is None:
        derivatives_dir = DERIVATIVES_DIR
    
    if participants_df is None:
        participants_df = load_participants_tsv()
    
    subject_paths = {}
    
    for subject_id in participants_df['participant_id']:
        # Construct expected path pattern
        eeg_dir = derivatives_dir / subject_id / 'eeg'
        
        # Find .set file (pattern: sub-XXX_task-eyesclosed_eeg.set)
        set_files = list(eeg_dir.glob(f'{subject_id}_task-*_eeg.set'))
        
        if set_files:
            subject_paths[subject_id] = set_files[0]
        else:
            logger.warning(f"No EEG file found for {subject_id}")
    
    logger.info(f"Found EEG files for {len(subject_paths)}/{len(participants_df)} subjects")
    
    return subject_paths


def load_eeg_data(
    subject_id: str,
    subject_paths: Optional[Dict[str, Path]] = None,
    preload: bool = False,
    verbose: bool = False
) -> Optional[Raw]:
    """
    Load EEG data from a .set file using MNE.
    
    Args:
        subject_id: Subject identifier (e.g., 'sub-001')
        subject_paths: Dictionary of subject paths (optional, computes if None)
        preload: Whether to preload data into memory
        verbose: MNE verbosity level
        
    Returns:
        MNE Raw object or None if loading fails
    """
    if subject_paths is None:
        subject_paths = get_subject_paths()
    
    if subject_id not in subject_paths:
        logger.error(f"Subject {subject_id} not found in subject paths")
        return None
    
    filepath = subject_paths[subject_id]
    
    try:
        # Load .set file (EEGLAB format)
        raw = mne.io.read_raw_eeglab(
            filepath,
            preload=preload,
            verbose=verbose
        )
        
        logger.info(f"Loaded {subject_id}: {raw.n_times} samples, {raw.info['nchan']} channels")
        logger.debug(f"  Sampling freq: {raw.info['sfreq']} Hz")
        logger.debug(f"  Duration: {raw.n_times / raw.info['sfreq']:.2f} seconds")
        
        return raw
        
    except Exception as e:
        logger.error(f"Failed to load {subject_id}: {e}")
        return None


def validate_dataset(
    participants_df: Optional[pd.DataFrame] = None,
    subject_paths: Optional[Dict[str, Path]] = None,
    check_content: bool = False
) -> Tuple[bool, Dict]:
    """
    Validate the entire dataset - check all 88 subjects have valid EEG files.
    
    Args:
        participants_df: DataFrame with participant info
        subject_paths: Dictionary of subject paths
        check_content: Whether to actually load and check file contents
        
    Returns:
        Tuple of (is_valid, validation_report)
    """
    logger.info("Validating dataset...")
    
    if participants_df is None:
        participants_df = load_participants_tsv()
    
    if subject_paths is None:
        subject_paths = get_subject_paths(participants_df=participants_df)
    
    report = {
        'total_subjects': len(participants_df),
        'found_files': len(subject_paths),
        'missing_subjects': [],
        'invalid_files': [],
        'group_counts': participants_df['group_name'].value_counts().to_dict(),
        'subjects_by_group': {},
        'channel_counts': {},
        'sampling_freqs': set(),
        'durations': {},
    }
    
    # Group subjects by diagnosis
    for group in ['AD', 'FTD', 'CN']:
        group_subjects = participants_df[participants_df['group_name'] == group]['participant_id'].tolist()
        report['subjects_by_group'][group] = group_subjects
    
    # Check for missing subjects
    for subject_id in participants_df['participant_id']:
        if subject_id not in subject_paths:
            report['missing_subjects'].append(subject_id)
    
    # Check file contents if requested
    if check_content:
        for subject_id, filepath in subject_paths.items():
            try:
                raw = load_eeg_data(subject_id, subject_paths, preload=False)
                if raw is None:
                    report['invalid_files'].append(subject_id)
                else:
                    # Collect metadata
                    n_chans = raw.info['nchan']
                    sfreq = raw.info['sfreq']
                    duration = raw.n_times / sfreq
                    
                    report['channel_counts'][n_chans] = report['channel_counts'].get(n_chans, 0) + 1
                    report['sampling_freqs'].add(sfreq)
                    report['durations'][subject_id] = duration
                    
            except Exception as e:
                logger.error(f"Error validating {subject_id}: {e}")
                report['invalid_files'].append(subject_id)
        
        report['sampling_freqs'] = list(report['sampling_freqs'])
    
    # Determine validity
    is_valid = (
        len(report['missing_subjects']) == 0 and
        len(report['invalid_files']) == 0 and
        report['total_subjects'] == 88
    )
    
    report['is_valid'] = is_valid
    
    # Log summary
    logger.info("=" * 60)
    logger.info("VALIDATION REPORT")
    logger.info("=" * 60)
    logger.info(f"Total subjects: {report['total_subjects']}")
    logger.info(f"Found files: {report['found_files']}")
    logger.info(f"Missing subjects: {len(report['missing_subjects'])}")
    logger.info(f"Invalid files: {len(report['invalid_files'])}")
    logger.info(f"Group distribution: {report['group_counts']}")
    logger.info(f"Dataset valid: {is_valid}")
    
    return is_valid, report


def get_subject_info(
    subject_id: str,
    participants_df: Optional[pd.DataFrame] = None
) -> Optional[Dict]:
    """
    Get metadata for a specific subject.
    
    Args:
        subject_id: Subject identifier
        participants_df: DataFrame with participant info
        
    Returns:
        Dictionary with subject metadata
    """
    if participants_df is None:
        participants_df = load_participants_tsv()
    
    subject_row = participants_df[participants_df['participant_id'] == subject_id]
    
    if len(subject_row) == 0:
        logger.warning(f"Subject {subject_id} not found in participants")
        return None
    
    row = subject_row.iloc[0]
    
    return {
        'participant_id': row['participant_id'],
        'gender': row['Gender'],
        'age': row['Age'],
        'group': row['group_name'],
        'mmse': row['MMSE'],
        'label': row['label']
    }


def compute_class_weights(
    participants_df: Optional[pd.DataFrame] = None
) -> Dict[str, float]:
    """
    Compute class weights based on sample distribution.
    
    Args:
        participants_df: DataFrame with participant info
        
    Returns:
        Dictionary mapping class name to weight
    """
    if participants_df is None:
        participants_df = load_participants_tsv()
    
    # Count samples per class
    class_counts = participants_df['group_name'].value_counts().to_dict()
    
    # Compute inverse frequency weights
    total = sum(class_counts.values())
    n_classes = len(class_counts)
    
    weights = {}
    for class_name, count in class_counts.items():
        # Inverse frequency weighting
        weights[class_name] = total / (n_classes * count)
    
    # Normalize so AD (majority class) = 1.0
    ad_weight = weights.get('AD', 1.0)
    weights = {k: v / ad_weight for k, v in weights.items()}
    
    logger.info(f"Computed class weights: {weights}")
    
    return weights


def list_all_eeg_files(
    derivatives_dir: Optional[Path] = None
) -> List[Path]:
    """
    List all EEG .set files in the derivatives directory.
    
    Args:
        derivatives_dir: Path to derivatives directory
        
    Returns:
        List of paths to .set files
    """
    if derivatives_dir is None:
        derivatives_dir = DERIVATIVES_DIR
    
    set_files = list(derivatives_dir.rglob('*.set'))
    logger.info(f"Found {len(set_files)} .set files in {derivatives_dir}")
    
    return sorted(set_files)


# Convenience function to get all data info at once
def get_dataset_info(
    check_content: bool = False
) -> Dict:
    """
    Get comprehensive dataset information.
    
    Returns:
        Dictionary with all dataset information
    """
    participants_df = load_participants_tsv()
    subject_paths = get_subject_paths(participants_df=participants_df)
    is_valid, validation_report = validate_dataset(
        participants_df, subject_paths, check_content
    )
    class_weights = compute_class_weights(participants_df)
    
    info = {
        'participants': participants_df,
        'subject_paths': subject_paths,
        'validation': validation_report,
        'class_weights': class_weights,
        'is_valid': is_valid
    }
    
    return info


if __name__ == '__main__':
    # Test the module
    print("Testing EEG Loader Module")
    print("=" * 60)
    
    # Load participants
    participants = load_participants_tsv()
    print(f"\nParticipants loaded: {len(participants)}")
    print(participants.head())
    
    # Get subject paths
    paths = get_subject_paths(participants_df=participants)
    print(f"\nSubject paths found: {len(paths)}")
    
    # Validate dataset
    is_valid, report = validate_dataset(participants, paths, check_content=False)
    print(f"\nDataset valid: {is_valid}")
    
    # Compute class weights
    weights = compute_class_weights(participants)
    print(f"\nClass weights: {weights}")
    
    # List all files
    files = list_all_eeg_files()
    print(f"\nTotal .set files: {len(files)}")
