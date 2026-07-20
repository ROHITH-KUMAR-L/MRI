"""
Model loading utilities for the Streamlit application.
Handles model initialization, checkpoint loading, EEG preprocessing, and inference.
"""

import io
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
import streamlit as st

# Project imports
from src.config import CHECKPOINTS_DIR
from src.data.preprocessing import full_preprocessing_pipeline
from src.data.scalogram import process_segment_to_scalogram
from src.data.augmentation import get_val_transforms
from src.models.hybrid_model import AlzheimerNet
from src.utils.logging import get_logger

logger = get_logger('app.model_loader')

CLASS_NAMES = ['AD (Alzheimer\'s Disease)', 'FTD (Frontotemporal Dementia)', 'CN (Cognitively Normal)']
CLASS_SHORT  = ['AD', 'FTD', 'CN']

HF_MODEL_REPO = "rohithkumarl/alzheimernet-checkpoint"
HF_MODEL_FILE = "best_model.pth"


def download_model_from_hf(target_path: Path) -> bool:
    """Download model checkpoint from Hugging Face Hub."""
    try:
        import os
        from huggingface_hub import hf_hub_download
        token = os.environ.get("HF_TOKEN")
        logger.info(f"Downloading model from Hugging Face: {HF_MODEL_REPO}")
        downloaded = hf_hub_download(
            repo_id=HF_MODEL_REPO,
            filename=HF_MODEL_FILE,
            local_dir=str(target_path.parent),
            token=token
        )
        # hf_hub_download may return a cache path; ensure file is at target
        import shutil
        if Path(downloaded) != target_path:
            shutil.copy2(downloaded, target_path)
        logger.info(f"Model downloaded to {target_path}")
        return True
    except Exception as e:
        logger.error(f"Failed to download model from HF: {e}")
        return False


@st.cache_resource(show_spinner="Loading model weights...")
def load_trained_model(
    checkpoint_path: Optional[str] = None,
    device: Optional[str] = None
) -> Tuple[nn.Module, str]:
    """
    Load AlzheimerNet with trained weights.
    Falls back to downloading from Hugging Face Hub if local checkpoint not found.

    Args:
        checkpoint_path: Path to .pth checkpoint file. Defaults to outputs/checkpoints/best_model.pth.
        device: 'cuda' or 'cpu'. Auto-detected if None.

    Returns:
        (model, device)
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if checkpoint_path is None:
        checkpoint_path = str(CHECKPOINTS_DIR / 'best_model.pth')

    model = AlzheimerNet(num_classes=3, pretrained=False, dropout=0.5)

    ckpt_p = Path(checkpoint_path)

    # Try local file first, then download from Hugging Face Hub
    if not ckpt_p.exists():
        logger.warning(f"No checkpoint at {checkpoint_path}, attempting HF download...")
        download_model_from_hf(ckpt_p)

    if ckpt_p.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f"Loaded checkpoint from {checkpoint_path}")
    else:
        logger.error(f"No checkpoint found locally or on HF. Using untrained model.")

    model = model.to(device)
    model.eval()
    return model, device


def preprocess_uploaded_eeg(file_path: str) -> List[np.ndarray]:
    """
    Run full preprocessing pipeline on an uploaded .set file.

    Args:
        file_path: Path to the .set EEG file.

    Returns:
        List of preprocessed segments, each of shape (n_channels, n_times).
    """
    import mne
    mne.set_log_level('WARNING')

    try:
        raw = mne.io.read_raw_eeglab(file_path, preload=True, verbose=False)
        segments = full_preprocessing_pipeline(raw, reject_artifacts=False, verbose=False)
        logger.info(f"Preprocessed {file_path}: {len(segments)} segments")
        return segments
    except Exception as e:
        logger.error(f"Preprocessing failed: {e}")
        raise


def segment_to_pil(segment: np.ndarray) -> Image.Image:
    """Convert a single EEG segment to a PIL scalogram image."""
    return process_segment_to_scalogram(segment)


def predict_single_scalogram(
    model: nn.Module,
    scalogram_image: Image.Image,
    device: str
) -> Dict[str, float]:
    """
    Run inference on a single PIL scalogram image.

    Args:
        model: Loaded AlzheimerNet.
        scalogram_image: 224x224 RGB PIL Image.
        device: Inference device.

    Returns:
        Dict mapping class names to probabilities.
    """
    transform = get_val_transforms()
    tensor = transform(scalogram_image).unsqueeze(0).to(device)  # (1, 3, H, W)

    model.eval()
    with torch.no_grad():
        with torch.amp.autocast(device, enabled=(device == 'cuda')):
            logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    return {CLASS_SHORT[i]: float(probs[i]) for i in range(len(CLASS_SHORT))}


def predict_from_segments(
    model: nn.Module,
    segments: List[np.ndarray],
    device: str
) -> Dict:
    """
    Predict class for each segment and aggregate by majority vote.

    Returns:
        {
            'prediction': 'AD' | 'FTD' | 'CN',
            'confidence': float,
            'per_segment_probs': list of dicts,
            'avg_probs': dict
        }
    """
    all_probs = []

    for seg in segments:
        img = process_segment_to_scalogram(seg)
        probs = predict_single_scalogram(model, img, device)
        all_probs.append(probs)

    # Aggregate by averaging probabilities across segments
    avg_probs = {cls: float(np.mean([p[cls] for p in all_probs])) for cls in CLASS_SHORT}
    predicted_class = max(avg_probs, key=avg_probs.get)
    confidence = avg_probs[predicted_class]

    return {
        'prediction': predicted_class,
        'confidence': confidence,
        'avg_probs': avg_probs,
        'per_segment_probs': all_probs,
        'n_segments': len(segments)
    }


def generate_explanation(
    model: nn.Module,
    scalogram_image: Image.Image,
    device: str,
    target_class: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate Grad-CAM explanation for a scalogram.

    Returns:
        (cam, overlay_rgb): Grad-CAM map (H, W) and overlay (H, W, 3) as numpy arrays.
    """
    from src.evaluation.gradcam import GradCAM, overlay_cam_on_image, get_target_layer
    import cv2

    transform = get_val_transforms()
    tensor = transform(scalogram_image).unsqueeze(0).to(device)

    target_layer = get_target_layer(model)
    grad_cam = GradCAM(model, target_layer)

    cam = grad_cam.generate_cam(tensor, target_class=target_class)
    grad_cam.remove_hooks()

    # Convert PIL to numpy for overlay
    img_np = np.array(scalogram_image.resize((224, 224))).astype(np.uint8)
    overlay = overlay_cam_on_image(img_np, cam, alpha=0.45)

    return cam, overlay
