"""
Visualization utilities for training curves, data exploration, and result plotting.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns


def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Optional[Path] = None,
    title: str = 'Training History'
) -> None:
    """
    Plot training and validation loss/accuracy curves.

    Args:
        history: Dict with keys like 'train_loss', 'val_loss', 'train_acc', 'val_acc', 'val_f1'.
        save_path: If provided, save the figure to this path.
        title: Plot title.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    epochs = range(1, len(history.get('train_loss', [])) + 1)

    # Loss
    if 'train_loss' in history and 'val_loss' in history:
        axes[0].plot(epochs, history['train_loss'], label='Train Loss', color='#3498db')
        axes[0].plot(epochs, history['val_loss'], label='Val Loss', color='#e74c3c')
        axes[0].set_title('Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(alpha=0.3)

    # Accuracy
    if 'train_acc' in history and 'val_acc' in history:
        axes[1].plot(epochs, history['train_acc'], label='Train Acc', color='#3498db')
        axes[1].plot(epochs, history['val_acc'], label='Val Acc', color='#e74c3c')
        axes[1].set_title('Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        axes[1].grid(alpha=0.3)

    # F1
    if 'val_f1' in history:
        axes[2].plot(epochs, history['val_f1'], label='Val F1 (Macro)', color='#2ecc71')
        axes[2].set_title('F1 Score')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('F1')
        axes[2].legend()
        axes[2].grid(alpha=0.3)

    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_class_distribution(
    labels: np.ndarray,
    class_names: List[str],
    save_path: Optional[Path] = None,
    title: str = 'Class Distribution'
) -> None:
    """
    Bar chart of class sample counts.

    Args:
        labels: Integer label array.
        class_names: List of class name strings.
        save_path: Optional save path.
        title: Plot title.
    """
    unique, counts = np.unique(labels, return_counts=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    colors = ['#e74c3c', '#f39c12', '#2ecc71']
    bars = ax.bar([class_names[i] for i in unique], counts, color=colors[:len(unique)])
    ax.set_title(title)
    ax.set_ylabel('Count')
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                str(count), ha='center', fontweight='bold')
    plt.tight_layout()
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_scalogram_gallery(
    images: List,
    labels: List[str],
    save_path: Optional[Path] = None,
    title: str = 'Sample Scalograms'
) -> None:
    """
    Display a grid of sample scalogram images with labels.

    Args:
        images: List of PIL Images or numpy arrays.
        labels: Corresponding label strings.
        save_path: Optional save path.
        title: Plot title.
    """
    n = min(len(images), 9)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    if rows * cols == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for i in range(n):
        img = images[i]
        if hasattr(img, 'numpy'):
            img = img.numpy().transpose(1, 2, 0)
        axes[i].imshow(img)
        axes[i].set_title(labels[i], fontsize=10)
        axes[i].axis('off')

    for i in range(n, len(axes)):
        axes[i].axis('off')

    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def load_training_history(history_path: Path) -> Dict[str, List[float]]:
    """
    Load a training history JSON file saved by the Trainer.

    Args:
        history_path: Path to training_history.json.

    Returns:
        Dictionary with metric lists.
    """
    with open(history_path) as f:
        return json.load(f)
