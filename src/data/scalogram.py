"""
CWT Scalogram Generation for EEG signals.
Optimized for speed: cv2 colormap, reduced frequency bins, subset channel averaging.
"""

import numpy as np
import pywt
import cv2
from PIL import Image
from pathlib import Path
from typing import Tuple, Union

from src.config import eeg_config


# Channels to use for CWT (subset of 19 for speed, covers all brain regions)
# Frontal, Central, Parietal, Temporal, Occipital
def compute_cwt(
    segment: np.ndarray,
    sfreq: float = 500.0,
    fmin: float = 0.5,
    fmax: float = 45.0,
    n_freqs: int = 22,
    wavelet_name: str = 'morlet'
) -> np.ndarray:
    """
    Compute CWT for all channels and average absolute values.

    Args:
        segment: (n_channels, n_times)
        sfreq: Sampling frequency
        fmin: Min frequency
        fmax: Max frequency
        n_freqs: Number of frequency bins (22 is enough for 224px image)

    Returns:
        (n_freqs, n_times) averaged absolute CWT
    """
    n_channels, n_times = segment.shape
    dt = 1.0 / sfreq
    wavelet = 'cmor1.5-1.0'

    frequencies = np.logspace(np.log10(fmin), np.log10(fmax), n_freqs)
    scales = pywt.frequency2scale(wavelet, frequencies * dt)

    cwt_accum = np.zeros((n_freqs, n_times))
    for c in range(n_channels):
        coeffs, _ = pywt.cwt(segment[c], scales, wavelet, sampling_period=dt)
        cwt_accum += np.abs(coeffs)

    return cwt_accum / n_channels


def normalize_scalogram(scalogram: np.ndarray) -> np.ndarray:
    """Normalize to [0, 255] uint8."""
    vmin, vmax = scalogram.min(), scalogram.max()
    if vmax - vmin == 0:
        return np.zeros_like(scalogram, dtype=np.uint8)
    return ((scalogram - vmin) / (vmax - vmin) * 255.0).astype(np.uint8)


def scalogram_to_rgb(
    scalogram: np.ndarray,
    target_size: Tuple[int, int] = (224, 224),
) -> Image.Image:
    """
    Convert 2D scalogram to RGB image using cv2 colormap (much faster than matplotlib).
    """
    resized = cv2.resize(scalogram, target_size, interpolation=cv2.INTER_LANCZOS4)
    rgb = cv2.applyColorMap(resized, cv2.COLORMAP_VIRIDIS)
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def save_scalogram(image: Image.Image, save_path: Union[str, Path]) -> None:
    """Save PIL Image to disk."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(save_path, format='PNG')


def process_segment_to_scalogram(
    segment: np.ndarray,
    target_size: Tuple[int, int] = (224, 224),
) -> Image.Image:
    """
    Full pipeline: EEG segment → CWT → normalize → RGB PIL Image.
    """
    cwt_out = compute_cwt(
        segment,
        sfreq=eeg_config.sfreq,
        fmin=eeg_config.cwt_fmin,
        fmax=eeg_config.cwt_fmax,
        n_freqs=eeg_config.cwt_n_freqs,
    )
    normalized = normalize_scalogram(cwt_out)
    return scalogram_to_rgb(normalized, target_size=target_size)
