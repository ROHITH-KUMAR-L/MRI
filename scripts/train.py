"""
Train Script for AlzheimerNet.

Runs training with 80/20 stratified split, AMP, weighted loss, and early stopping.
Saves the best checkpoint to outputs/checkpoints/.

Usage:
    python scripts/train.py [options]
    python scripts/train.py --epochs 100 --batch_size 16 --lr 1e-4
"""

import argparse
import json
import sys
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CHECKPOINTS_DIR, SCALOGRAMS_DIR, RESULTS_DIR, LOGS_DIR,
    training_config, model_config
)
from src.data.dataset import EEGScalogramDataset, create_dataloaders, get_class_weights
from src.models.hybrid_model import AlzheimerNet
from src.training.losses import get_weighted_loss
from src.training.trainer import Trainer
from src.utils.logging import get_logger
from src.utils.seed import set_seed

logger = get_logger('train')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train AlzheimerNet on EEG CWT Scalograms."
    )
    parser.add_argument('--epochs',       type=int,   default=100,   help='Max training epochs')
    parser.add_argument('--batch_size',   type=int,   default=16,    help='Training batch size')
    parser.add_argument('--lr',           type=float, default=1e-4,  help='Initial learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01,  help='AdamW weight decay')
    parser.add_argument('--patience',     type=int,   default=15,    help='Early stopping patience')
    parser.add_argument('--grad_accum',   type=int,   default=2,     help='Gradient accumulation steps (effective batch = batch_size * grad_accum)')
    parser.add_argument('--num_workers',  type=int,   default=4,     help='DataLoader worker count')
    parser.add_argument('--seed',         type=int,   default=42,    help='Random seed')
    parser.add_argument('--dropout',      type=float, default=0.5,   help='Classifier head dropout')
    parser.add_argument('--pretrained',   action='store_true', default=True, help='Use ImageNet pre-trained weights')
    parser.add_argument('--no_amp',       action='store_true',       help='Disable AMP (use FP32)')
    parser.add_argument('--metadata_csv', type=str,   default=None,  help='Path to scalogram metadata CSV')
    parser.add_argument('--checkpoint_name', type=str, default='best_model.pth', help='Checkpoint filename')
    return parser.parse_args()


def load_metadata(metadata_csv: str) -> pd.DataFrame:
    """Load the metadata CSV produced by generate_scalograms.py."""
    if metadata_csv is None:
        # Default search locations
        candidates = [
            SCALOGRAMS_DIR / 'metadata.csv',
            SCALOGRAMS_DIR.parent / 'metadata.csv',
        ]
        for p in candidates:
            if p.exists():
                metadata_csv = str(p)
                break
        else:
            raise FileNotFoundError(
                "metadata.csv not found. Run scripts/generate_scalograms.py first."
            )
    df = pd.read_csv(metadata_csv)
    logger.info(f"Loaded metadata: {len(df)} samples from {metadata_csv}")
    return df


def build_model(args: argparse.Namespace, device: str) -> nn.Module:
    """Build and return the AlzheimerNet model."""
    model = AlzheimerNet(
        num_classes=3,
        pretrained=args.pretrained,
        dropout=args.dropout
    )
    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model: AlzheimerNet | Total params: {total_params:,} | Trainable: {trainable_params:,}")
    return model


def main():
    args = parse_args()

    # Reproducibility
    set_seed(args.seed)

    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Device: {device}")
    if device == 'cuda':
        logger.info(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Ensure output dirs exist
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load metadata
    metadata_df = load_metadata(args.metadata_csv)

    # Subject-wise 80/20 split — no leakage across subjects
    labels = metadata_df['label'].values
    groups = metadata_df['subject_id'].values
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    # Take fold 0 as train/val: fold0_val = 20% held out
    train_idx, val_idx = next(iter(sgkf.split(metadata_df, labels, groups)))
    logger.info(f"Subject-wise split — Train: {len(train_idx)} windows, Val: {len(val_idx)} windows")
    logger.info(f"  Train subjects: {len(set(groups[train_idx]))}, Val subjects: {len(set(groups[val_idx]))}")

    # Compute class weights from training split only
    train_meta = metadata_df.iloc[train_idx]
    class_weights = get_class_weights(train_meta)
    logger.info(f"Class weights: {class_weights.tolist()}")

    # Create DataLoaders
    train_loader, val_loader = create_dataloaders(
        metadata_df=metadata_df,
        train_idx=train_idx,
        val_idx=val_idx,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device == 'cuda'),
        balance_classes=True
    )

    # Build model
    model = build_model(args, device)

    # Loss
    criterion = get_weighted_loss(class_weights, device=device)

    # Optimizer: AdamW
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    # LR Warmup then CosineAnnealingLR
    warmup_epochs = 5
    T_max = args.epochs - warmup_epochs

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        return 1.0

    warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=T_max, eta_min=1e-7
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs]
    )

    # Trainer
    use_amp = not args.no_amp and device == 'cuda'
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        use_amp=use_amp,
        gradient_accumulation_steps=args.grad_accum,
        checkpoint_dir=CHECKPOINTS_DIR
    )

    # Train
    history = trainer.train(
        num_epochs=args.epochs,
        early_stopping_patience=args.patience,
        checkpoint_name=args.checkpoint_name
    )

    # Save training history
    history_path = RESULTS_DIR / 'training_history.json'
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    logger.info(f"Training history saved to {history_path}")

    # Print final summary
    best_val_acc = max(history.get('val_acc', [0]))
    best_val_f1 = max(history.get('val_f1', [0]))
    logger.info(f"\nTraining complete!")
    logger.info(f"Best Val Accuracy: {best_val_acc:.4f}")
    logger.info(f"Best Val F1 (Macro): {best_val_f1:.4f}")
    logger.info(f"Checkpoint saved: {CHECKPOINTS_DIR / args.checkpoint_name}")


if __name__ == '__main__':
    main()
