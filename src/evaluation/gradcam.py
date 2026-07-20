"""
Grad-CAM Visualization for AlzheimerNet.
Generates class-discriminative localization maps on CWT scalogram images.
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from PIL import Image

from src.utils.logging import get_logger

logger = get_logger('gradcam')

CLASS_NAMES = ['AD', 'FTD', 'CN']


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping.
    Registers forward and backward hooks on a target layer to generate saliency maps.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        """
        Args:
            model: The AlzheimerNet (or any CNN) model.
            target_layer: The convolutional layer to hook (e.g., last block of EfficientNet).
        """
        self.model = model
        self.target_layer = target_layer

        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None

        # Register hooks
        self._forward_hook = target_layer.register_forward_hook(self._save_activations)
        self._backward_hook = target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, input, output):
        self._activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        self._gradients = grad_output[0].detach()

    def remove_hooks(self):
        """Deregister hooks to free memory."""
        self._forward_hook.remove()
        self._backward_hook.remove()

    def generate_cam(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None
    ) -> np.ndarray:
        """
        Generate Grad-CAM heatmap for a single input image.

        Args:
            input_tensor: Tensor of shape (1, C, H, W)
            target_class: Class index to generate CAM for. If None, uses argmax.

        Returns:
            cam: Normalized heatmap as np.float32 array of shape (H, W), values in [0, 1].
        """
        self.model.eval()

        # Forward pass (with gradient tracking)
        self.model.zero_grad()
        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        # Backward pass for target class
        class_score = output[0, target_class]
        class_score.backward()

        # Global average pooling of gradients
        # gradients: (1, C, H, W)
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        # Weighted combination of activation maps
        cam = (weights * self._activations).sum(dim=1).squeeze(0)  # (H, W)

        # ReLU (focus on positive influences)
        cam = torch.clamp(cam, min=0).cpu().numpy()

        # Normalize to [0, 1]
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam.astype(np.float32)

    def __call__(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None
    ) -> np.ndarray:
        return self.generate_cam(input_tensor, target_class)


def overlay_cam_on_image(
    image: np.ndarray,
    cam: np.ndarray,
    alpha: float = 0.4,
    colormap: int = cv2.COLORMAP_JET
) -> np.ndarray:
    """
    Overlay a Grad-CAM heatmap on the original image.

    Args:
        image: Original RGB image as (H, W, 3) uint8 array.
        cam: Grad-CAM map as (h, w) float32 array in [0, 1].
        alpha: Blending factor (how much heatmap to show).
        colormap: OpenCV colormap to apply.

    Returns:
        Overlaid RGB image as (H, W, 3) uint8 array.
    """
    H, W = image.shape[:2]

    # Resize CAM to match image
    cam_resized = cv2.resize(cam, (W, H))

    # Apply colormap (produces BGR)
    heatmap_bgr = cv2.applyColorMap((cam_resized * 255).astype(np.uint8), colormap)

    # Convert original image to BGR for blending
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # Blend
    overlay_bgr = cv2.addWeighted(image_bgr, 1 - alpha, heatmap_bgr, alpha, 0)

    # Convert back to RGB
    overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
    return overlay_rgb


def get_target_layer(model: nn.Module) -> nn.Module:
    """
    Automatically retrieve the last convolutional block of the EfficientNet-B3 backbone.
    This is the most common layer used for Grad-CAM on EfficientNet models.
    """
    # Access backbone's last block via timm's feature extractor interface
    backbone = model.backbone
    # In timm's EfficientNet, the last block is in `blocks[-1]`
    try:
        target_layer = backbone.blocks[-1]
        logger.info(f"Grad-CAM target layer: {type(target_layer).__name__} (EfficientNet last block)")
    except AttributeError:
        # Fallback to the full backbone as a proxy
        target_layer = backbone
        logger.warning("Could not identify backbone.blocks, using full backbone as target.")
    return target_layer


def generate_explanations(
    model: nn.Module,
    loader,
    device: str,
    save_dir: Path,
    num_samples_per_class: int = 5,
    class_names: List[str] = CLASS_NAMES
) -> None:
    """
    Generate and save Grad-CAM explanations for sample images from each class.

    Saves:
        <save_dir>/<class_name>/original_<i>.png
        <save_dir>/<class_name>/heatmap_<i>.png
        <save_dir>/<class_name>/overlay_<i>.png

    Args:
        model: Trained AlzheimerNet.
        loader: DataLoader (validation or test).
        device: 'cuda' or 'cpu'.
        save_dir: Root directory for saving explanation images.
        num_samples_per_class: Number of samples per class to explain.
        class_names: List of class label names.
    """
    target_layer = get_target_layer(model)
    grad_cam = GradCAM(model, target_layer)

    # Track how many we've saved per class
    saved_per_class = {i: 0 for i in range(len(class_names))}
    max_per_class = num_samples_per_class
    total_needed = len(class_names) * max_per_class

    # ImageNet normalization stats for de-normalization
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    model.eval()

    for images, labels in loader:
        if sum(saved_per_class.values()) >= total_needed:
            break

        for i in range(len(images)):
            lbl = int(labels[i].item())
            if saved_per_class[lbl] >= max_per_class:
                continue

            # Single image tensor: (1, C, H, W)
            img_tensor = images[i:i+1].to(device)

            # Generate CAM
            cam = grad_cam.generate_cam(img_tensor, target_class=lbl)

            # De-normalize for display
            img_np = images[i].permute(1, 2, 0).numpy()  # (H, W, C)
            img_np = (img_np * std + mean)
            img_np = np.clip(img_np * 255, 0, 255).astype(np.uint8)

            # Create overlay
            overlay = overlay_cam_on_image(img_np, cam, alpha=0.45)

            # Save
            class_name = class_names[lbl]
            class_dir = save_dir / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            n = saved_per_class[lbl]

            Image.fromarray(img_np).save(class_dir / f'original_{n:03d}.png')
            Image.fromarray((cam * 255).astype(np.uint8)).save(class_dir / f'heatmap_{n:03d}.png')
            Image.fromarray(overlay).save(class_dir / f'overlay_{n:03d}.png')

            saved_per_class[lbl] += 1

        if sum(saved_per_class.values()) >= total_needed:
            break

    grad_cam.remove_hooks()
    logger.info(f"Grad-CAM explanations saved to {save_dir}")
    for i, name in enumerate(class_names):
        logger.info(f"  {name}: {saved_per_class[i]} samples")
