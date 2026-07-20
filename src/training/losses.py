"""
Loss functions for Alzheimer's Disease Classification.
Provides class-weighted losses and label smoothing options.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Union


def get_weighted_loss(
    class_weights: Union[torch.Tensor, List[float], Dict[str, float]],
    label_smoothing: float = 0.1,
    device: str = 'cuda'
) -> nn.Module:
    """
    Get a class-weighted CrossEntropyLoss module with label smoothing.
    
    Args:
        class_weights: Tensor, list, or dict containing weights for each class
        label_smoothing: Label smoothing factor (0.0 to 1.0)
        device: Active computing device
        
    Returns:
        torch.nn.CrossEntropyLoss module
    """
    # Convert weights to tensor
    if isinstance(class_weights, dict):
        # Order must be AD (0), FTD (1), CN (2)
        weight_list = [
            class_weights.get('AD', 1.0),
            class_weights.get('FTD', 1.0),
            class_weights.get('CN', 1.0)
        ]
        weight_tensor = torch.tensor(weight_list, dtype=torch.float32, device=device)
    elif isinstance(class_weights, list):
        weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    elif isinstance(class_weights, torch.Tensor):
        weight_tensor = class_weights.to(device)
    else:
        weight_tensor = None
        
    criterion = nn.CrossEntropyLoss(
        weight=weight_tensor,
        label_smoothing=label_smoothing
    )
    
    return criterion
