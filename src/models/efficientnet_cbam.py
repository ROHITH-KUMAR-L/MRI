"""
Convolutional Block Attention Module (CBAM) implementation.
Contains Channel Attention, Spatial Attention, and the unified CBAM block.
"""

import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    """Channel Attention Module of CBAM."""
    
    def __init__(self, in_channels: int, reduction_ratio: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # Shared MLP
        self.shared_mlp = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction_ratio, in_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        
        # Squeeze spatial dimensions
        avg_out = self.avg_pool(x).view(b, c)
        max_out = self.max_pool(x).view(b, c)
        
        # Apply MLP to pooled features
        avg_attn = self.shared_mlp(avg_out)
        max_attn = self.shared_mlp(max_out)
        
        # Sum attention maps and activate
        attn = self.sigmoid(avg_attn + max_attn).view(b, c, 1, 1)
        
        return x * attn


class SpatialAttention(nn.Module):
    """Spatial Attention Module of CBAM."""
    
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        assert kernel_size in (3, 7), "Kernel size must be 3 or 7"
        padding = 3 if kernel_size == 7 else 1
        
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Squeeze channel dimension
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        
        # Concatenate along channel dimension
        concat = torch.cat([avg_out, max_out], dim=1)
        
        # Convolution + Sigmoid
        attn = self.sigmoid(self.conv(concat))
        
        return x * attn


class CBAM(nn.Module):
    """Unified Convolutional Block Attention Module."""
    
    def __init__(self, in_channels: int, reduction_ratio: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channel_attn = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_attn = SpatialAttention(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.channel_attn(x)
        out = self.spatial_attn(out)
        return out
