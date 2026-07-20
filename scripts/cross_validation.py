"""
5-Fold Stratified Cross-Validation Script for AlzheimerNet.

Trains the model from scratch on each fold and aggregates statistics.

Usage:
    python scripts/cross_validation.py [options]
    python scripts/cross_validation.py --n_folds 5 --epochs 50
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CHECKPOINTS_DIR, SCALOGRAMS_DIR, RESULTS_DIR, LOGS_DIR
from src.data.dataset import create_dataloaders, get_class_weights
from src.models.hybrid_model import AlzheimerNet
from src.training.losses import get_weighted_loss
from src.training.trainer import Trainer
from src.evaluation.evaluate import (
    evaluate_model, compute_per_class_metrics, compute_roc_auc,
    plot_confusion_matrix
)
from src.utils.logging import get_logger
from src.utils.seed import set_seed

logger = get_logger('cross_validation')
CLASS_NAMES = ['AD', 'FTD', 'CN']


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='5-fold stratified CV for AlzheimerNet.')
    parser.add_argument('--n_folds',     type=int,   default=5,     help='Number of CV folds')
    parser.add_argument('--epochs',      type=int,   default=50,    help='Max epochs per fold')
    parser.add_argument('--batch_size',  type=int,   default=16,    help='Training batch size')
    parser.add_argument('--lr',          type=float, default=1e-4,  help='Learning rate')
    parser.add_argument('--weight_decay',type=float, default=0.01,  help='AdamW weight decay')
    parser.add_argument('--patience',    type=int,   default=10,    help='Early stopping patience per fold')
    parser.add_argument('--grad_accum',  type=int,   default=2,     help='Gradient accumulation steps')
    parser.add_argument('--num_workers', type=int,   default=4,     help='DataLoader workers')
    parser.add_argument('--seed',        type=int,   default=42,    help='Random seed')
    parser.add_argument('--metadata_csv',type=str,   default=None,  help='Path to scalogram metadata CSV')
    parser.add_argument('--no_amp',      action='store_true',       help='Disable AMP')
    return parser.parse_args()


def load_metadata(metadata_csv: str) -> pd.DataFrame:
    if metadata_csv is None:
        for p in [SCALOGRAMS_DIR / 'metadata.csv', SCALOGRAMS_DIR.parent / 'metadata.csv']:
            if p.exists():
                return pd.read_csv(str(p))
        raise FileNotFoundError("metadata.csv not found. Run generate_scalograms.py first.")
    return pd.read_csv(metadata_csv)


def train_fold(
    fold: int,
    metadata_df: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    args: argparse.Namespace,
    device: str
) -> dict:
    """Train one fold and return evaluation metrics."""
    set_seed(args.seed + fold)  # Different seed per fold for diversity

    logger.info(f"\n{'='*60}")
    logger.info(f"FOLD {fold+1}/{args.n_folds}")
    logger.info(f"Train: {len(train_idx)} | Val: {len(val_idx)}")
    logger.info(f"{'='*60}")

    # Compute class weights from fold's training data
    train_meta = metadata_df.iloc[train_idx]
    class_weights = get_class_weights(train_meta)

    # DataLoaders
    train_loader, val_loader = create_dataloaders(
        metadata_df=metadata_df,
        train_idx=train_idx,
        val_idx=val_idx,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device == 'cuda'),
        balance_classes=True
    )

    # Fresh model for each fold
    model = AlzheimerNet(num_classes=3, pretrained=True, dropout=0.5)
    model = model.to(device)

    criterion = get_weighted_loss(class_weights, device=device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-7
    )

    checkpoint_name = f'cv_fold_{fold+1}.pth'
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
        checkpoint_dir=CHECKPOINTS_DIR / 'cv_folds'
    )

    history = trainer.train(
        num_epochs=args.epochs,
        early_stopping_patience=args.patience,
        checkpoint_name=checkpoint_name
    )

    # Load best checkpoint for this fold
    best_ckpt = CHECKPOINTS_DIR / 'cv_folds' / checkpoint_name
    if best_ckpt.exists():
        ckpt = torch.load(best_ckpt, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        logger.info(f"Loaded best fold checkpoint (epoch {ckpt.get('epoch', '?')})")

    # Evaluate on validation set
    preds, true_labels, probs = evaluate_model(model, val_loader, device)
    metrics = compute_per_class_metrics(preds, true_labels, CLASS_NAMES)
    auc = compute_roc_auc(true_labels, probs, CLASS_NAMES)
    metrics.update(auc)

    # Save fold confusion matrix
    cm_path = RESULTS_DIR / 'cv_results' / f'fold_{fold+1}_confusion_matrix.png'
    plot_confusion_matrix(preds, true_labels, CLASS_NAMES, save_path=cm_path,
                          title=f'Fold {fold+1} Confusion Matrix')

    logger.info(f"Fold {fold+1} Results | Acc: {metrics['accuracy']:.4f} | F1: {metrics['macro_f1']:.4f}")
    return metrics


def main():
    args = parse_args()
    set_seed(args.seed)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Device: {device}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / 'cv_results').mkdir(parents=True, exist_ok=True)
    (CHECKPOINTS_DIR / 'cv_folds').mkdir(parents=True, exist_ok=True)

    metadata_df = load_metadata(args.metadata_csv)
    labels = metadata_df['label'].values
    groups = metadata_df['subject_id'].values
    logger.info(f"Total samples: {len(metadata_df)}")
    logger.info(f"Total subjects: {len(set(groups))}")

    # Subject-wise Stratified Group K-Fold (no leakage)
    skf = StratifiedGroupKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(metadata_df, labels, groups)):
        result = train_fold(fold, metadata_df, train_idx, val_idx, args, device)
        fold_results.append(result)

    # Aggregate results
    logger.info(f"\n{'='*60}")
    logger.info(f"CROSS-VALIDATION RESULTS ({args.n_folds} folds)")
    logger.info(f"{'='*60}")

    key_metrics = ['accuracy', 'macro_f1', 'macro_precision', 'macro_recall', 'cohen_kappa', 'macro_auc']
    agg = {}

    for metric in key_metrics:
        values = [r.get(metric, float('nan')) for r in fold_results]
        values = [v for v in values if not np.isnan(v)]
        mean = np.mean(values)
        std = np.std(values)
        agg[metric] = {'mean': float(mean), 'std': float(std), 'values': values}
        logger.info(f"{metric:20s}: {mean:.4f} ± {std:.4f}")

    # Save CV summary
    cv_summary = {
        'n_folds': args.n_folds,
        'per_fold_results': fold_results,
        'aggregated': agg
    }
    cv_path = RESULTS_DIR / 'cv_results' / 'cv_summary.json'
    with open(cv_path, 'w') as f:
        json.dump(cv_summary, f, indent=2, default=str)
    logger.info(f"\nCV summary saved to {cv_path}")


if __name__ == '__main__':
    main()
