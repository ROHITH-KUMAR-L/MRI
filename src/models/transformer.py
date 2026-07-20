"""
Transformer Encoder Module implementation.
Processes refined spatial features as sequence tokens to capture long-range contextual relationships.
"""

import torch
import torch.nn as nn
from typing import Optional


class PatchEmbedding(nn.Module):
    """
    Flattens spatial dimensions of CNN feature maps into sequence tokens.
    Adds learnable positional embeddings.
    """
    
    def __init__(self, in_channels: int, embed_dim: int, patch_size: int = 1, num_patches: int = 49):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_patches = num_patches
        
        # Projection layer (if input channels != embed_dim, otherwise Identity)
        if in_channels != embed_dim:
            self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        else:
            self.proj = nn.Identity()
            
        # Learnable positional embeddings
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        
        # Initialize pos_embed
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input shape: (B, C, H, W)
        x = self.proj(x)  # (B, D, H', W')
        
        # Flatten spatial dimensions: (B, D, H'*W') -> (B, H'*W', D)
        x = x.flatten(2).transpose(1, 2)
        
        # Add positional embedding
        x = x + self.pos_embed
        
        return x


class MultiHeadSelfAttention(nn.Module):
    """Standard Multi-Head Self-Attention module."""
    
    def __init__(self, embed_dim: int, num_heads: int = 12, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        assert embed_dim % num_heads == 0, "Embedding dimension must be divisible by num_heads"
        
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.size()
        
        # Generate QKV projections: (B, N, 3*D) -> (B, N, 3, num_heads, head_dim) -> transpose/permute
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # each has shape (B, num_heads, N, head_dim)
        
        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, num_heads, N, N)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        # Context extraction: (B, num_heads, N, head_dim) -> (B, N, D)
        x = (attn @ v).transpose(1, 2).reshape(b, n, d)
        
        # Output projection
        x = self.proj(x)
        x = self.proj_drop(x)
        
        return x


class TransformerBlock(nn.Module):
    """Transformer block consisting of Multi-Head Self-Attention followed by MLP."""
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads=num_heads, dropout=dropout)
        
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-LN structure
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerEncoder(nn.Module):
    """Transformer Encoder containing a stack of Transformer blocks."""
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 12,
        num_layers: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return x
