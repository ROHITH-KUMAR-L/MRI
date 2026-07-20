"""
EEG Preprocessing Pipeline
Implements bandpass filtering, notch filtering, artifact rejection, and segmentation.
"""

import numpy as np
from typing import List, Tuple, Optional, Union
from pathlib import Path
import logging

import mne
from mne.io import Raw, RawArray

# Project imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.config import eeg_config
from src.utils.logging import get_logger

logger = get_logger('preprocessing')


def bandpass_filter(
    raw: Raw,
    l_freq: float = None,
    h_freq: float = None,
    method: str = 'fir',
    verbose: bool = False
) -> Raw:
    """
    Apply bandpass filter to EEG data.
    
    Args:
        raw: MNE Raw object
        l_freq: Low cutoff frequency (Hz)
        h_freq: High cutoff frequency (Hz)
        method: Filter method ('fir' or 'iir')
        verbose: Verbosity level
        
    Returns:
        Filtered Raw object
    """
    if l_freq is None:
        l_freq = eeg_config.bandpass_low
    if h_freq is None:
        h_freq = eeg_config.bandpass_high
    
    logger.info(f"Applying bandpass filter: {l_freq}-{h_freq} Hz")
    
    raw_filtered = raw.copy().filter(
        l_freq=l_freq,
        h_freq=h_freq,
        method=method,
        verbose=verbose
    )
    
    return raw_filtered


def apply_notch_filter(
    raw: Raw,
    freqs: Union[float, List[float]] = None,
    verbose: bool = False
) -> Raw:
    """
    Apply notch filter to remove power line noise.
    
    Args:
        raw: MNE Raw object
        freqs: Frequency/frequencies to notch out (Hz)
        verbose: Verbosity level
        
    Returns:
        Filtered Raw object
    """
    if freqs is None:
        freqs = eeg_config.notch_freq
    
    logger.info(f"Applying notch filter at {freqs} Hz")
    
    raw_notched = raw.copy().notch_filter(
        freqs=freqs,
        verbose=verbose
    )
    
    return raw_notched


def apply_zscore_normalization(
    raw: Raw,
    channel_wise: bool = True
) -> Raw:
    """
    Apply z-score normalization to EEG data.
    
    Args:
        raw: MNE Raw object (must be preloaded)
        channel_wise: Normalize each channel independently
        
    Returns:
        Normalized Raw object
    """
    raw_norm = raw.copy()
    data = raw_norm.get_data()
    
    if channel_wise:
        # Normalize each channel independently
        mean = data.mean(axis=1, keepdims=True)
        std = data.std(axis=1, keepdims=True)
        data = (data - mean) / (std + 1e-8)
    else:
        # Global normalization
        mean = data.mean()
        std = data.std()
        data = (data - mean) / (std + 1e-8)
    
    raw_norm._data = data
    logger.debug("Applied z-score normalization")
    
    return raw_norm


def segment_eeg(
    raw: Raw,
    window_size: float = None,
    overlap: float = None,
    verbose: bool = False
) -> List[np.ndarray]:
    """
    Segment continuous EEG into fixed-length windows.
    
    Args:
        raw: MNE Raw object
        window_size: Window duration in seconds
        overlap: Overlap between windows in seconds
        verbose: Verbosity level
        
    Returns:
        List of numpy arrays, each shape (n_channels, window_samples)
    """
    if window_size is None:
        window_size = eeg_config.window_size
    if overlap is None:
        overlap = eeg_config.window_overlap
    
    # Get data info
    sfreq = raw.info['sfreq']
    n_samples = raw.n_times
    window_samples = int(window_size * sfreq)
    overlap_samples = int(overlap * sfreq)
    step_samples = window_samples - overlap_samples
    
    logger.info(f"Segmenting EEG: window={window_size}s, overlap={overlap}s")
    logger.info(f"Window samples: {window_samples}, step: {step_samples}")
    
    # Check if data is preloaded
    if not raw.preload:
        logger.info("Loading data into memory for segmentation...")
        raw.load_data()
    
    data = raw.get_data()
    
    segments = []
    start_idx = 0
    
    while start_idx + window_samples <= n_samples:
        end_idx = start_idx + window_samples
        segment = data[:, start_idx:end_idx]
        segments.append(segment)
        start_idx += step_samples
    
    logger.info(f"Created {len(segments)} segments from {n_samples/sfreq:.2f}s of data")
    
    return segments


def reject_artifacts_amplitude(
    segments: List[np.ndarray],
    reject_threshold_uv: float = 300.0,
    flat_threshold_uv: float = 0.5
) -> Tuple[List[np.ndarray], List[int]]:
    """
    Reject segments with amplitude artifacts.

    Args:
        segments: List of EEG segments
        reject_threshold_uv: Peak-to-peak threshold in microvolts (reject above).
            Default 300 uV suits preprocessed BIDS EEG data (typical segment
            PTP ranges 100-250 uV after bandpass filtering).
        flat_threshold_uv: Flat channel threshold in microvolts (reject below)

    Returns:
        Tuple of (clean_segments, rejected_indices)
    """
    clean_segments = []
    rejected_indices = []

    for i, segment in enumerate(segments):
        # Compute peak-to-peak amplitude per channel
        ptp = segment.max(axis=1) - segment.min(axis=1)

        # Check for too high amplitude (artifact)
        if np.any(ptp > reject_threshold_uv * 1e-6):  # Convert uV to V
            rejected_indices.append(i)
            continue

        # Check for flat channels
        if np.any(ptp < flat_threshold_uv * 1e-6):
            rejected_indices.append(i)
            continue

        clean_segments.append(segment)

    logger.info(f"Rejected {len(rejected_indices)}/{len(segments)} segments with amplitude artifacts")

    return clean_segments, rejected_indices


def reject_artifacts_automatic(
    raw: Raw,
    reject: Optional[dict] = None,
    flat: Optional[dict] = None
) -> Raw:
    """
    Apply automatic artifact rejection using MNE's built-in methods.
    
    Args:
        raw: MNE Raw object
        reject: Rejection parameters (peak-to-peak thresholds)
        flat: Flat channel parameters
        
    Returns:
        Cleaned Raw object
    """
    if reject is None:
        reject = {'eeg': 100e-6}  # 100 uV threshold
    if flat is None:
        flat = {'eeg': 1e-6}  # 1 uV flat threshold
    
    logger.info("Applying automatic artifact rejection...")
    
    # Create epochs for rejection (will drop bad epochs)
    # Using arbitrary event for continuous data
    events = mne.make_fixed_length_events(raw, duration=1.0)
    epochs = mne.Epochs(
        raw, events, tmin=0, tmax=1.0,
        reject=reject, flat=flat,
        baseline=None, preload=True, verbose=False
    )
    
    # Get dropped epoch indices
    dropped = np.where(~epochs.drop_log)[0]
    logger.info(f"Dropped {len(dropped)} 1-second epochs due to artifacts")
    
    # Return concatenated clean data
    return epochs.get_data()


def preprocess_pipeline(
    raw: Raw,
    apply_bandpass: bool = True,
    apply_notch: bool = True,
    apply_normalize: bool = True,
    l_freq: float = None,
    h_freq: float = None,
    notch_freq: float = None,
    verbose: bool = False
) -> Raw:
    """
    Complete preprocessing pipeline for EEG data.
    
    Args:
        raw: MNE Raw object
        apply_bandpass: Whether to apply bandpass filter
        apply_notch: Whether to apply notch filter
        apply_normalize: Whether to apply z-score normalization
        l_freq: Bandpass low frequency
        h_freq: Bandpass high frequency
        notch_freq: Notch frequency
        verbose: Verbosity level
        
    Returns:
        Preprocessed Raw object
    """
    logger.info(f"Starting preprocessing pipeline for {raw.info['nchan']} channels")
    
    # Make a copy to avoid modifying original
    raw_processed = raw.copy()
    
    # 1. Bandpass filter
    if apply_bandpass:
        raw_processed = bandpass_filter(
            raw_processed, l_freq=l_freq, h_freq=h_freq, verbose=verbose
        )
    
    # 2. Notch filter
    if apply_notch:
        raw_processed = apply_notch_filter(
            raw_processed, freqs=notch_freq, verbose=verbose
        )
    
    # 3. Z-score normalization
    if apply_normalize:
        raw_processed.load_data()  # Ensure data is loaded
        raw_processed = apply_zscore_normalization(raw_processed)
    
    logger.info("Preprocessing pipeline completed")
    
    return raw_processed


def full_preprocessing_pipeline(
    raw: Raw,
    window_size: float = None,
    overlap: float = None,
    reject_artifacts: bool = False,
    verbose: bool = False
) -> List[np.ndarray]:
    """
    Full preprocessing pipeline including segmentation.
    
    Args:
        raw: MNE Raw object
        window_size: Window duration in seconds
        overlap: Overlap between windows
        reject_artifacts: Whether to reject amplitude artifacts
        verbose: Verbosity level
        
    Returns:
        List of preprocessed EEG segments
    """
    # Apply preprocessing without normalization first (so signal is in Volts)
    raw_processed = preprocess_pipeline(raw, apply_normalize=False, verbose=verbose)
    
    # Segment the data
    segments = segment_eeg(
        raw_processed,
        window_size=window_size,
        overlap=overlap,
        verbose=verbose
    )
    
    # Reject artifacts on raw/filtered signal
    if reject_artifacts:
        segments, rejected = reject_artifacts_amplitude(segments)
        
    # Apply z-score normalization to each clean segment channel-wise
    normalized_segments = []
    for seg in segments:
        mean = seg.mean(axis=1, keepdims=True)
        std = seg.std(axis=1, keepdims=True)
        # Avoid division by zero
        norm_seg = (seg - mean) / (std + 1e-8)
        normalized_segments.append(norm_seg)
        
    return normalized_segments


def segment_to_numpy(
    segment: np.ndarray,
    channel_names: List[str] = None
) -> np.ndarray:
    """
    Convert a segment to a standardized numpy array.
    
    Args:
        segment: EEG segment array (n_channels, n_samples)
        channel_names: Optional channel names for ordering
        
    Returns:
        Numpy array with standardized format
    """
    # Ensure correct shape
    if segment.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {segment.shape}")
    
    return segment.astype(np.float32)


class EEGPreprocessor:
    """
    EEG Preprocessor class for batch processing multiple subjects.
    """
    
    def __init__(
        self,
        bandpass_low: float = None,
        bandpass_high: float = None,
        notch_freq: float = None,
        window_size: float = None,
        window_overlap: float = None,
        reject_artifacts: bool = True
    ):
        """
        Initialize EEG Preprocessor.
        
        Args:
            bandpass_low: Low cutoff frequency
            bandpass_high: High cutoff frequency
            notch_freq: Notch filter frequency
            window_size: Segmentation window size
            window_overlap: Window overlap
            reject_artifacts: Whether to reject artifacts
        """
        self.bandpass_low = bandpass_low or eeg_config.bandpass_low
        self.bandpass_high = bandpass_high or eeg_config.bandpass_high
        self.notch_freq = notch_freq or eeg_config.notch_freq
        self.window_size = window_size or eeg_config.window_size
        self.window_overlap = window_overlap or eeg_config.window_overlap
        self.reject_artifacts = reject_artifacts
        
        logger.info("EEGPreprocessor initialized")
        logger.info(f"  Bandpass: {self.bandpass_low}-{self.bandpass_high} Hz")
        logger.info(f"  Notch: {self.notch_freq} Hz")
        logger.info(f"  Window: {self.window_size}s")
    
    def process(
        self,
        raw: Raw,
        verbose: bool = False
    ) -> List[np.ndarray]:
        """
        Process a single Raw object.
        
        Args:
            raw: MNE Raw object
            verbose: Verbosity level
            
        Returns:
            List of preprocessed segments
        """
        return full_preprocessing_pipeline(
            raw,
            window_size=self.window_size,
            overlap=self.window_overlap,
            reject_artifacts=self.reject_artifacts,
            verbose=verbose
        )
    
    def process_subject(
        self,
        subject_id: str,
        subject_paths: dict = None,
        verbose: bool = False
    ) -> Tuple[List[np.ndarray], dict]:
        """
        Process EEG data for a single subject.
        
        Args:
            subject_id: Subject identifier
            subject_paths: Dictionary of subject paths
            verbose: Verbosity level
            
        Returns:
            Tuple of (segments, metadata)
        """
        from .eeg_loader import load_eeg_data, get_subject_info
        
        # Load raw data
        raw = load_eeg_data(subject_id, subject_paths, preload=True)
        if raw is None:
            return [], {}
        
        # Get subject info
        info = get_subject_info(subject_id)
        
        # Process
        segments = self.process(raw, verbose=verbose)
        
        # Create metadata
        metadata = {
            'subject_id': subject_id,
            'group': info['group'] if info else None,
            'label': info['label'] if info else None,
            'n_segments': len(segments),
            'n_channels': raw.info['nchan'],
            'sfreq': raw.info['sfreq'],
            'window_size': self.window_size,
        }
        
        return segments, metadata


if __name__ == '__main__':
    print("Testing Preprocessing Module")
    print("=" * 60)
    
    # Create synthetic EEG data for testing
    n_channels = 19
    sfreq = 500
    duration = 60  # seconds
    
    # Generate random data
    np.random.seed(42)
    data = np.random.randn(n_channels, int(duration * sfreq)) * 1e-6
    
    # Create MNE info
    ch_names = eeg_config.channel_names
    ch_types = ['eeg'] * n_channels
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
    
    # Create Raw object
    raw = RawArray(data, info)
    print(f"Created synthetic EEG: {raw.n_times} samples, {raw.info['nchan']} channels")
    
    # Test preprocessing
    raw_processed = preprocess_pipeline(raw)
    print(f"Preprocessed: {raw_processed.n_times} samples")
    
    # Test segmentation
    segments = segment_eeg(raw_processed, window_size=5.0, overlap=0.0)
    print(f"Segments: {len(segments)}, shape: {segments[0].shape}")
    
    # Test full pipeline
    preprocessor = EEGPreprocessor()
    segments2 = preprocessor.process(raw)
    print(f"Full pipeline: {len(segments2)} segments")
    print(f"Segment shape: {segments2[0].shape}")
