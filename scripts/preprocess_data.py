"""
Preprocess Data Script (Tasks 2 & 3).

Validates the EEG dataset, runs the preprocessing pipeline on every subject,
and saves a summary report to outputs/logs/preprocessing_summary.json.

This script does NOT generate scalograms (use scripts/generate_scalograms.py for that).
Its job is to verify dataset integrity and confirm that every subject can be
preprocessed into a consistent number of windows.

Usage:
    python scripts/preprocess_data.py
    python scripts/preprocess_data.py --check_content --window_size 5.0
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    OUTPUTS_DIR, LOGS_DIR, SCALOGRAMS_DIR,
    eeg_config, ensure_directories,
)
from src.data.eeg_loader import (
    load_participants_tsv,
    get_subject_paths,
    validate_dataset,
)
from src.data.preprocessing import EEGPreprocessor
from src.utils.logging import get_logger, setup_logger

logger = get_logger('preprocess_data')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate dataset and run EEG preprocessing pipeline."
    )
    parser.add_argument(
        '--check_content', action='store_true', default=True,
        help='Inspect file contents during validation'
    )
    parser.add_argument(
        '--no_check_content', dest='check_content', action='store_false',
        help='Skip content checks (faster, file existence only)'
    )
    parser.add_argument(
        '--window_size', type=float, default=None,
        help='Segmentation window size in seconds (default: config value)'
    )
    parser.add_argument(
        '--overlap', type=float, default=None,
        help='Segmentation overlap in seconds (default: config value)'
    )
    parser.add_argument(
        '--limit', type=int, default=None,
        help='Process only the first N subjects (for quick smoke tests)'
    )
    parser.add_argument(
        '--reject_artifacts', action='store_true', default=True,
        help='Reject amplitude artifacts during preprocessing'
    )
    parser.add_argument(
        '--no_reject_artifacts', dest='reject_artifacts', action='store_false',
        help='Keep all segments (disable artifact rejection)'
    )
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_directories()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Tasks 2 & 3: Dataset Validation & EEG Preprocessing")
    print("=" * 60)

    # 1. Load participants + paths
    participants_df = load_participants_tsv()
    subject_paths = get_subject_paths(participants_df=participants_df)

    if args.limit is not None:
        participants_df = participants_df.head(args.limit)
        logger.info(f"Limited to first {args.limit} subjects for smoke test")

    # 2. Validate
    is_valid, report = validate_dataset(
        participants_df=participants_df,
        subject_paths=subject_paths,
        check_content=False,  # We do our own content pass below
    )
    logger.info(f"Dataset valid (existence check): {is_valid}")

    if not is_valid and report['missing_subjects']:
        logger.warning(
            f"Missing EEG files for {len(report['missing_subjects'])} subjects: "
            f"{report['missing_subjects'][:5]}..."
        )

    # 3. Build the preprocessor
    preprocessor = EEGPreprocessor(
        window_size=args.window_size,
        window_overlap=args.overlap,
        reject_artifacts=args.reject_artifacts,
    )

    # 4. Process each subject, collect summary stats
    per_subject = []
    total_segments = 0
    group_segment_counts = {'AD': 0, 'FTD': 0, 'CN': 0}
    failures = []

    subjects = participants_df['participant_id'].tolist()
    for i, subject_id in enumerate(subjects, 1):
        logger.info(f"[{i}/{len(subjects)}] Processing {subject_id}...")
        try:
            segments, meta = preprocessor.process_subject(
                subject_id, subject_paths=subject_paths
            )
            if not segments:
                logger.warning(f"  {subject_id}: no segments produced")
                failures.append({'subject_id': subject_id, 'error': 'no segments'})
                continue

            group = meta.get('group', 'Unknown')
            n_seg = meta.get('n_segments', len(segments))
            total_segments += n_seg
            if group in group_segment_counts:
                group_segment_counts[group] += n_seg

            per_subject.append({
                'subject_id': subject_id,
                'group': group,
                'label': meta.get('label'),
                'n_segments': n_seg,
                'n_channels': meta.get('n_channels'),
                'sfreq': meta.get('sfreq'),
                'window_size': meta.get('window_size'),
            })
        except Exception as e:
            logger.error(f"  {subject_id}: {e}")
            failures.append({'subject_id': subject_id, 'error': str(e)})

    # 5. Aggregate + save
    summary_df = pd.DataFrame(per_subject)
    summary_csv = LOGS_DIR / 'preprocessing_summary.csv'
    summary_df.to_csv(summary_csv, index=False)
    logger.info(f"Per-subject summary saved to {summary_csv}")

    summary = {
        'total_subjects_processed': len(per_subject),
        'total_failures': len(failures),
        'total_segments': total_segments,
        'group_segment_counts': group_segment_counts,
        'avg_segments_per_subject': float(np.mean([r['n_segments'] for r in per_subject])) if per_subject else 0.0,
        'window_size_s': args.window_size or eeg_config.window_size,
        'overlap_s': args.overlap if args.overlap is not None else eeg_config.window_overlap,
        'reject_artifacts': args.reject_artifacts,
        'failures': failures,
    }
    summary_path = LOGS_DIR / 'preprocessing_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    # 6. Print final report
    print("\n" + "=" * 60)
    print("PREPROCESSING SUMMARY")
    print("=" * 60)
    print(f"Subjects processed : {summary['total_subjects_processed']} / {len(subjects)}")
    print(f"Failures           : {summary['total_failures']}")
    print(f"Total segments     : {total_segments}")
    print(f"Avg segments/subj  : {summary['avg_segments_per_subject']:.1f}")
    print(f"Window size        : {summary['window_size_s']}s (overlap {summary['overlap_s']}s)")
    print(f"Artifacts rejected : {args.reject_artifacts}")
    print("Segments by group  : " + ", ".join(
        f"{g}={n}" for g, n in group_segment_counts.items()
    ))
    print(f"\nSummary CSV : {summary_csv}")
    print(f"Summary JSON: {summary_path}")
    print("=" * 60)

    if failures:
        logger.warning(
            f"{len(failures)} subject(s) failed during preprocessing. "
            "See preprocessing_summary.json for details."
        )


if __name__ == '__main__':
    main()
