"""
Script to batch generate CWT scalograms from preprocessed EEG segments for all subjects.
Utilizes multiprocessing to accelerate wavelet transform computations.

Usage:
    python scripts/generate_scalograms.py
    python scripts/generate_scalograms.py --limit 5
    python scripts/generate_scalograms.py --workers 4
"""

import multiprocessing
import os
import sys
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import time


def parse_args():
    parser = argparse.ArgumentParser(description="Batch CWT scalogram generation.")
    parser.add_argument('--limit', type=int, default=None,
                        help='Process only the first N subjects (for testing)')
    parser.add_argument('--workers', type=int, default=None,
                        help='Number of parallel workers (default: cpu_count - 1)')
    return parser.parse_args()


def _process_one_subject(args):
    """
    Process all segments for a single subject and save their scalograms.
    Runs inside a worker process — all imports happen locally.
    """
    subject_id, group_name, label, eeg_filepath_str = args

    # Local imports so worker processes are self-contained
    import mne
    mne.set_log_level('WARNING')
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.config import SCALOGRAMS_DIR, eeg_config
    from src.data.preprocessing import EEGPreprocessor
    from src.data.scalogram import process_segment_to_scalogram, save_scalogram

    try:
        eeg_filepath = Path(eeg_filepath_str)
        raw = mne.io.read_raw_eeglab(str(eeg_filepath), preload=True, verbose=False)
        preprocessor = EEGPreprocessor(reject_artifacts=True)
        segments = preprocessor.process(raw, verbose=False)

        if not segments:
            return []

        subject_records = []
        for i, segment in enumerate(segments):
            image = process_segment_to_scalogram(segment, target_size=eeg_config.scalogram_size)
            filename = f"window_{i:03d}.png"
            rel_path = Path(group_name) / subject_id / filename
            full_path = SCALOGRAMS_DIR / rel_path
            save_scalogram(image, full_path)

            subject_records.append({
                'filepath': str(Path('scalograms') / rel_path).replace('\\', '/'),
                'subject_id': subject_id,
                'group': group_name,
                'label': label,
                'window_idx': i
            })

        return subject_records

    except Exception as e:
        return []


def main():
    args = parse_args()

    # Add project root to path for main process
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(PROJECT_ROOT))

    from src.config import ensure_directories, SCALOGRAMS_DIR
    from src.data.eeg_loader import load_participants_tsv, get_subject_paths
    from src.utils.logging import get_logger

    logger = get_logger('generate_scalograms')

    print("=" * 60)
    print("Batch CWT Scalogram Generation")
    print("=" * 60)

    ensure_directories()

    # Load participant metadata
    participants_df = load_participants_tsv()
    subject_paths = get_subject_paths(participants_df=participants_df)

    # Build task list — pass string paths, not Path objects (pickling safety)
    tasks = []
    for _, row in participants_df.iterrows():
        sub_id = row['participant_id']
        if sub_id in subject_paths:
            tasks.append((
                sub_id,
                row['group_name'],
                row['label'],
                str(subject_paths[sub_id])
            ))

    if args.limit is not None:
        tasks = tasks[:args.limit]
        logger.info(f'Limited to first {args.limit} subjects')

    logger.info(f'Total subjects to process: {len(tasks)}')

    num_workers = args.workers or max(1, multiprocessing.cpu_count() - 1)
    logger.info(f'Using {num_workers} worker processes')

    start_time = time.time()

    all_records = []
    # Use spawn for Windows compatibility
    ctx = multiprocessing.get_context('spawn')
    with ctx.Pool(processes=num_workers) as pool:
        results = list(tqdm(
            pool.imap(_process_one_subject, tasks),
            total=len(tasks),
            desc="Generating Scalograms"
        ))
        for res in results:
            all_records.extend(res)

    # Save metadata CSV
    metadata_df = pd.DataFrame(all_records)
    metadata_csv_path = SCALOGRAMS_DIR / "metadata.csv"
    metadata_df.to_csv(metadata_csv_path, index=False)

    duration = time.time() - start_time
    print("\n" + "=" * 60)
    print("PROCESSING COMPLETED")
    print("=" * 60)
    print(f"Total Scalograms generated: {len(metadata_df)}")
    print(f"Metadata file saved to:    {metadata_csv_path}")
    print(f"Time elapsed:              {duration:.2f}s ({duration/60:.2f} min)")
    print("=" * 60 + "\n")


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
