"""
Hybrid CNN-Transformer Model (AlzheimerNet).
Combines EfficientNet-B3 backbone, CBAM attention, and a Transformer Encoder.
"""

import torch
import torch.nn as nn
import timm
from typing import Dict, Tuple, Optional

# Project imports
from src.config import model_config
from src.models.efficientnet_cbam import CBAM
from src.models.transformer import PatchEmbedding, TransformerEncoder


class AlzheimerNet(nn.Module):
    """
    AlzheimerNet: A Hybrid CNN-Transformer architecture.
    EfficientNet-B3 (CNN features) -> CBAM (Attention) -> Transformer (Global relationships) -> Classifier.
    """
    
    def __init__(
        self,
        num_classes: int = 3,
        pretrained: bool = True,
        dropout: float = 0.5
    ):
        super().__init__()
        
        # 1. Feature Extractor (CNN Backbone)
        # We load efficientnet_b3 from timm without the head (num_classes=0) to keep spatial feature maps.
        # Output shape for EfficientNet-B3 is (B, 1536, 7, 7) for 224x224 input.
        self.backbone = timm.create_model(
            model_config.backbone_name,
            pretrained=pretrained,
            num_classes=0
        )
        
        # Get feature dimensions dynamically
        feature_dim = model_config.feature_dim  # 1536
        
        # 2. Convolutional Block Attention Module (CBAM)
        self.cbam = CBAM(
            in_channels=feature_dim,
            reduction_ratio=model_config.cbam_reduction_ratio
        )
        
        # 3. Patch Embedding + Positional Encoding
        self.patch_embed = PatchEmbedding(
            in_channels=feature_dim,
            embed_dim=feature_dim,
            patch_size=1,
            num_patches=49  # 7x7 grid
        )
        
        # 4. Transformer Encoder
        self.transformer = TransformerEncoder(
            embed_dim=feature_dim,
            num_heads=model_config.num_heads,
            num_layers=model_config.num_layers,
            mlp_ratio=model_config.mlp_ratio,
            dropout=model_config.dropout
        )
        
        # 5. Classifier Head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feature_dim, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Extract spatial feature maps from backbone: shape (B, 1536, 7, 7)
        features = self.backbone.forward_features(x)
        
        # Apply CBAM attention: shape (B, 1536, 7, 7)
        attn_features = self.cbam(features)
        
        # Embed and flatten to sequence tokens: shape (B, 49, 1536)
        seq_tokens = self.patch_embed(attn_features)
        
        # Process through Transformer: shape (B, 49, 1536)
        refined_tokens = self.transformer(seq_tokens)
        
        # Global Average Pooling (average along the sequence dimension)
        pooled = torch.mean(refined_tokens, dim=1)  # (B, 1536)
        
        # Classification prediction
        out = self.classifier(pooled)
        
        return out

    def get_attention_maps(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Extract internal feature maps and attention maps for Grad-CAM.
        Useful for interpretability and debugging.
        """
        maps = {}
        # Get features
        features = self.backbone.forward_features(x)
        maps['backbone_features'] = features
        
        # Get CBAM features
        cbam_features = self.cbam(features)
        maps['cbam_features'] = cbam_features
        
        return maps
