"""
Evaluate Script.

Loads the best model checkpoint and runs full evaluation on the validation set.
Generates:
  - Classification report
  - Confusion matrix
  - ROC curves
  - Grad-CAM explanations
  - JSON metrics summary

Usage:
    python scripts/evaluate.py [options]
    python scripts/evaluate.py --checkpoint outputs/checkpoints/best_model.pth
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CHECKPOINTS_DIR, SCALOGRAMS_DIR, RESULTS_DIR
from src.data.dataset import EEGScalogramDataset, create_dataloaders
from src.data.augmentation import get_val_transforms
from src.models.hybrid_model import AlzheimerNet
from src.evaluation.evaluate import (
    evaluate_model, compute_per_class_metrics, compute_roc_auc,
    generate_classification_report, plot_confusion_matrix,
    plot_roc_curves, save_metrics
)
from src.evaluation.gradcam import generate_explanations
from src.utils.logging import get_logger
from src.utils.seed import set_seed

logger = get_logger('scripts.evaluate')

CLASS_NAMES = ['AD', 'FTD', 'CN']


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Evaluate trained AlzheimerNet.')
    parser.add_argument('--checkpoint',   type=str, default=None,       help='Path to model checkpoint')
    parser.add_argument('--metadata_csv', type=str, default=None,       help='Path to scalogram metadata CSV')
    parser.add_argument('--batch_size',   type=int, default=32,         help='Eval batch size')
    parser.add_argument('--num_workers',  type=int, default=4,          help='DataLoader workers')
    parser.add_argument('--seed',         type=int, default=42,         help='Random seed (must match training)')
    parser.add_argument('--num_gradcam',  type=int, default=5,          help='Number of Grad-CAM samples per class')
    parser.add_argument('--no_gradcam',   action='store_true',          help='Skip Grad-CAM generation')
    return parser.parse_args()


def find_checkpoint(checkpoint_arg: str) -> Path:
    if checkpoint_arg:
        return Path(checkpoint_arg)
    default = CHECKPOINTS_DIR / 'best_model.pth'
    if default.exists():
        return default
    raise FileNotFoundError(f"No checkpoint found at {default}. Specify --checkpoint.")


def load_metadata(metadata_csv: str) -> pd.DataFrame:
    if metadata_csv is None:
        candidates = [
            SCALOGRAMS_DIR / 'metadata.csv',
            SCALOGRAMS_DIR.parent / 'metadata.csv',
        ]
        for p in candidates:
            if p.exists():
                return pd.read_csv(p)
        raise FileNotFoundError("metadata.csv not found. Run generate_scalograms.py first.")
    return pd.read_csv(metadata_csv)


def main():
    args = parse_args()
    set_seed(args.seed)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Device: {device}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    explanations_dir = RESULTS_DIR / 'explanations'

    # Load metadata
    metadata_df = load_metadata(args.metadata_csv)

    # Subject-wise split — must match training split exactly
    labels = metadata_df['label'].values
    groups = metadata_df['subject_id'].values
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    train_idx, val_idx = next(iter(sgkf.split(metadata_df, labels, groups)))
    logger.info(f"Validation samples: {len(val_idx)} (from {len(set(groups[val_idx]))} subjects)")

    # Validation-only DataLoader
    val_metadata = metadata_df.iloc[val_idx].reset_index(drop=True)
    val_dataset = EEGScalogramDataset(
        metadata_df=val_metadata,
        transform=get_val_transforms()
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device == 'cuda')
    )

    # Load model
    checkpoint_path = find_checkpoint(args.checkpoint)
    model = AlzheimerNet(num_classes=3, pretrained=False, dropout=0.5)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    logger.info(f"Loaded checkpoint from {checkpoint_path} (Epoch {checkpoint.get('epoch', '?')})")

    # Evaluate
    logger.info("Running evaluation...")
    preds, true_labels, probs = evaluate_model(model, val_loader, device)

    # Metrics
    per_class = compute_per_class_metrics(preds, true_labels, CLASS_NAMES)
    auc_scores = compute_roc_auc(true_labels, probs, CLASS_NAMES)
    all_metrics = {**per_class, **auc_scores}

    # Save metrics JSON
    metrics_path = RESULTS_DIR / 'eval_metrics.json'
    save_metrics(all_metrics, metrics_path)

    # Classification report
    report = generate_classification_report(preds, true_labels, CLASS_NAMES)
    logger.info(f"\nClassification Report:\n{report}")
    (RESULTS_DIR / 'classification_report.txt').write_text(report)

    # Confusion matrix
    plot_confusion_matrix(preds, true_labels, CLASS_NAMES,
                          save_path=RESULTS_DIR / 'confusion_matrix.png')

    # ROC curves
    plot_roc_curves(true_labels, probs, CLASS_NAMES,
                    save_path=RESULTS_DIR / 'roc_curves.png')

    # Grad-CAM
    if not args.no_gradcam:
        logger.info("Generating Grad-CAM explanations...")
        generate_explanations(
            model=model,
            loader=val_loader,
            device=device,
            save_dir=explanations_dir,
            num_samples_per_class=args.num_gradcam,
            class_names=CLASS_NAMES
        )

    logger.info(f"\n{'='*60}")
    logger.info(f"EVALUATION SUMMARY")
    logger.info(f"{'='*60}")
    logger.info(f"Accuracy    : {all_metrics['accuracy']:.4f}")
    logger.info(f"Macro F1    : {all_metrics['macro_f1']:.4f}")
    logger.info(f"Cohen's κ   : {all_metrics['cohen_kappa']:.4f}")
    logger.info(f"Macro AUC   : {all_metrics.get('macro_auc', 'N/A')}")
    logger.info(f"Results saved to: {RESULTS_DIR}")


if __name__ == '__main__':
    main()
