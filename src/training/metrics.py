"""
Performance Evaluation Metrics for classification.
Calculates Accuracy, Precision, Recall, F1, Cohen's Kappa, and Confusion Matrix.
"""

import numpy as np
from typing import Dict, Tuple, List
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    cohen_kappa_score, confusion_matrix as sklearn_cm
)


def compute_metrics(
    y_pred: np.ndarray,
    y_true: np.ndarray
) -> Dict[str, float]:
    """
    Compute classification performance metrics.
    
    Args:
        y_pred: Array of predicted class labels (shape: N,)
        y_true: Array of ground-truth labels (shape: N,)
        
    Returns:
        Dictionary containing overall accuracy, per-class and macro metrics
    """
    # Overall accuracy
    acc = accuracy_score(y_true, y_pred)
    
    # Precision, Recall, F1 (macro and per-class)
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0
    )
    
    precision_class, recall_class, f1_class, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    
    # Cohen's Kappa
    kappa = cohen_kappa_score(y_true, y_pred)
    
    metrics = {
        'accuracy': float(acc),
        'precision_macro': float(precision_macro),
        'recall_macro': float(recall_macro),
        'f1_macro': float(f1_macro),
        'cohen_kappa': float(kappa)
    }
    
    # Add per-class metrics
    for idx, (p, r, f, s) in enumerate(zip(precision_class, recall_class, f1_class, support)):
        metrics[f'precision_class_{idx}'] = float(p)
        metrics[f'recall_class_{idx}'] = float(r)
        metrics[f'f1_class_{idx}'] = float(f)
        metrics[f'support_class_{idx}'] = int(s)
        
    return metrics


def compute_confusion_matrix(
    y_pred: np.ndarray,
    y_true: np.ndarray
) -> np.ndarray:
    """
    Compute confusion matrix.
    
    Args:
        y_pred: Array of predicted class labels
        y_true: Array of ground-truth labels
        
    Returns:
        Confusion matrix array
    """
    return sklearn_cm(y_true, y_pred)
