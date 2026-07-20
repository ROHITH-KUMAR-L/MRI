"""
Evaluation modules for model assessment and visualization.
"""

from .evaluate import (
    evaluate_model,
    compute_per_class_metrics,
    compute_roc_auc,
    generate_classification_report,
    plot_confusion_matrix,
    plot_roc_curves,
    save_metrics
)
from .gradcam import GradCAM, overlay_cam_on_image, generate_explanations, get_target_layer

__all__ = [
    'evaluate_model',
    'compute_per_class_metrics',
    'compute_roc_auc',
    'generate_classification_report',
    'plot_confusion_matrix',
    'plot_roc_curves',
    'save_metrics',
    'GradCAM',
    'overlay_cam_on_image',
    'generate_explanations',
    'get_target_layer'
]
