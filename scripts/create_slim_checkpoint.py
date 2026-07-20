"""Create a slim checkpoint with only model weights (no optimizer/scheduler)."""
import torch
from pathlib import Path

src = Path("outputs/checkpoints/best_model.pth")
dst = Path("outputs/checkpoints/best_model_slim.pth")

checkpoint = torch.load(src, map_location='cpu')
slim = {'model_state_dict': checkpoint['model_state_dict']}
torch.save(slim, dst)

print(f"Original: {src.stat().st_size / 1e6:.1f} MB")
print(f"Slim:     {dst.stat().st_size / 1e6:.1f} MB")
