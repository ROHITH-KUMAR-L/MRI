"""
Evaluation utilities for AlzheimerNet.
Provides functions to compute and visualize classification metrics.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for scripts
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix as sk_confusion_matrix,
    roc_auc_score, roc_curve, cohen_kappa_score,
    precision_recall_fscore_support
)
from torch.utils.data import DataLoader

from src.utils.logging import get_logger

logger = get_logger('evaluate')

CLASS_NAMES = ['AD', 'FTD', 'CN']   # label 0, 1, 2


# ---------------------------------------------------------------------------
# Core Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: str = 'cuda',
    return_probabilities: bool = True
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Run inference on loader and return raw predictions and labels.

    Returns:
        preds: (N,) integer predictions
        labels: (N,) integer ground-truth labels
        probs: (N, C) softmax probabilities if return_probabilities else None
    """
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)

        with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
            logits = model(images)

        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
        predictions = np.argmax(probabilities, axis=1)

        all_probs.append(probabilities)
        all_preds.append(predictions)
        all_labels.append(targets.numpy())

    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    probs = np.concatenate(all_probs) if return_probabilities else None

    return preds, labels, probs


# ---------------------------------------------------------------------------
# Metric Computation
# ---------------------------------------------------------------------------

def compute_per_class_metrics(
    preds: np.ndarray,
    labels: np.ndarray,
    class_names: List[str] = CLASS_NAMES
) -> Dict[str, float]:
    """Compute per-class precision, recall, and F1, plus macro/weighted averages."""
    prec, rec, f1, support = precision_recall_fscore_support(
        labels, preds, average=None, zero_division=0
    )
    macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(
        labels, preds, average='macro', zero_division=0
    )
    weighted_f1 = precision_recall_fscore_support(
        labels, preds, average='weighted', zero_division=0
    )[2]

    metrics: Dict[str, float] = {
        'accuracy': float(accuracy_score(labels, preds)),
        'macro_precision': float(macro_prec),
        'macro_recall': float(macro_rec),
        'macro_f1': float(macro_f1),
        'weighted_f1': float(weighted_f1),
        'cohen_kappa': float(cohen_kappa_score(labels, preds))
    }

    for i, name in enumerate(class_names):
        metrics[f'{name}_precision'] = float(prec[i]) if i < len(prec) else 0.0
        metrics[f'{name}_recall'] = float(rec[i]) if i < len(rec) else 0.0
        metrics[f'{name}_f1'] = float(f1[i]) if i < len(f1) else 0.0
        metrics[f'{name}_support'] = int(support[i]) if i < len(support) else 0

    return metrics


def compute_roc_auc(
    labels: np.ndarray,
    probs: np.ndarray,
    class_names: List[str] = CLASS_NAMES
) -> Dict[str, float]:
    """Compute one-vs-rest ROC-AUC for each class."""
    from sklearn.preprocessing import label_binarize
    n_classes = len(class_names)
    labels_bin = label_binarize(labels, classes=list(range(n_classes)))
    auc_scores = {}
    for i, name in enumerate(class_names):
        try:
            auc = roc_auc_score(labels_bin[:, i], probs[:, i])
            auc_scores[f'{name}_auc'] = float(auc)
        except Exception:
            auc_scores[f'{name}_auc'] = float('nan')
    auc_scores['macro_auc'] = float(np.nanmean(list(auc_scores.values())))
    return auc_scores


def generate_classification_report(
    preds: np.ndarray,
    labels: np.ndarray,
    class_names: List[str] = CLASS_NAMES
) -> str:
    """Return sklearn's full classification report string."""
    return classification_report(labels, preds, target_names=class_names, zero_division=0)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    preds: np.ndarray,
    labels: np.ndarray,
    class_names: List[str] = CLASS_NAMES,
    save_path: Optional[Path] = None,
    title: str = 'Confusion Matrix'
) -> np.ndarray:
    """
    Plot a normalized confusion matrix and optionally save to disk.

    Returns:
        cm: Raw confusion matrix (counts)
    """
    cm = sk_confusion_matrix(labels, preds)
    cm_normalized = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Raw counts
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names, ax=axes[0]
    )
    axes[0].set_title(f'{title} (Counts)')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')

    # Normalized
    sns.heatmap(
        cm_normalized, annot=True, fmt='.2%', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names, ax=axes[1]
    )
    axes[1].set_title(f'{title} (Normalized)')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')

    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Confusion matrix saved to {save_path}")

    plt.close(fig)
    return cm


def plot_roc_curves(
    labels: np.ndarray,
    probs: np.ndarray,
    class_names: List[str] = CLASS_NAMES,
    save_path: Optional[Path] = None
) -> None:
    """Plot one-vs-rest ROC curves for each class."""
    from sklearn.preprocessing import label_binarize
    n_classes = len(class_names)
    labels_bin = label_binarize(labels, classes=list(range(n_classes)))

    colors = ['#e74c3c', '#3498db', '#2ecc71']
    fig, ax = plt.subplots(figsize=(8, 6))

    for i, (name, color) in enumerate(zip(class_names, colors)):
        try:
            fpr, tpr, _ = roc_curve(labels_bin[:, i], probs[:, i])
            auc = roc_auc_score(labels_bin[:, i], probs[:, i])
            ax.plot(fpr, tpr, color=color, lw=2, label=f'{name} (AUC = {auc:.3f})')
        except Exception as e:
            logger.warning(f"ROC curve for class {name} failed: {e}")

    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves (One-vs-Rest)')
    ax.legend(loc='lower right')
    ax.grid(alpha=0.3)

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"ROC curves saved to {save_path}")

    plt.close(fig)


def save_metrics(metrics: Dict[str, float], save_path: Path) -> None:
    """Save metrics dict as JSON."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(metrics, f, indent=2, default=str)
    logger.info(f"Metrics saved to {save_path}")
