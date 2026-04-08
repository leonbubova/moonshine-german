"""
M-AILABS German → HuggingFace Dataset converter for Moonshine fine-tuning.

M-AILABS format:
  de_DE/
    by_book/
      female/{speaker}/{book}/wavs/*.wav + metadata.csv
      male/{speaker}/{book}/wavs/*.wav + metadata.csv
      mixed/{speaker}/{book}/wavs/*.wav + metadata.csv

metadata.csv format (pipe-separated, no header):
  filename_without_ext|original_text|normalized_text

Output: HuggingFace DatasetDict saved to disk with 'train' and 'test' splits.
Columns: audio (Audio), sentence (str), duration (float), input_length (int)

Usage:
  python prepare_mailabs.py \
    --input_dir /path/to/de_DE/by_book \
    --output_dir ./data/mailabs_german_split \
    --max_hours 15 \
    --test_ratio 0.1
"""

import argparse
import os
import csv
from pathlib import Path
from datasets import Dataset, DatasetDict, Audio
import soundfile as sf
import numpy as np


def find_metadata_files(input_dir: str) -> list[dict]:
    """Find all metadata.csv files and their associated wav directories."""
    entries = []
    input_path = Path(input_dir)

    for metadata_file in sorted(input_path.rglob("metadata.csv")):
        wavs_dir = metadata_file.parent / "wavs"
        if not wavs_dir.exists():
            print(f"  SKIP (no wavs/): {metadata_file}")
            continue

        # Determine gender from path: female/, male/, or mixed/
        rel = metadata_file.relative_to(input_path)
        parts = rel.parts
        gender = parts[0] if parts[0] in ("female", "male", "mixed") else "unknown"
        speaker = parts[1] if len(parts) > 1 else "unknown"

        with open(metadata_file, "r", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="|")
            for row in reader:
                if len(row) < 2:
                    continue
                filename = row[0].strip()
                # Use normalized text (col 2) if available, else original (col 1)
                text = row[2].strip() if len(row) >= 3 and row[2].strip() else row[1].strip()

                wav_path = wavs_dir / f"{filename}.wav"
                if not wav_path.exists():
                    continue

                entries.append({
                    "audio_path": str(wav_path),
                    "sentence": text,
                    "gender": gender,
                    "speaker": speaker,
                })

    return entries


def get_duration(audio_path: str) -> float:
    """Get audio duration in seconds."""
    info = sf.info(audio_path)
    return info.duration


def create_subset(entries: list[dict], max_hours: float) -> list[dict]:
    """Select entries up to max_hours of audio."""
    max_seconds = max_hours * 3600
    total_seconds = 0
    subset = []

    for entry in entries:
        dur = get_duration(entry["audio_path"])
        if dur < 1.0 or dur > 20.0:  # Skip very short/long clips
            continue
        total_seconds += dur
        entry["duration"] = dur
        subset.append(entry)
        if total_seconds >= max_seconds:
            break

    print(f"  Selected {len(subset)} samples, {total_seconds/3600:.1f}h audio")
    return subset


def build_dataset(entries: list[dict]) -> Dataset:
    """Convert entries to HuggingFace Dataset."""
    data = {
        "audio": [e["audio_path"] for e in entries],
        "sentence": [e["sentence"] for e in entries],
        "duration": [e["duration"] for e in entries],
    }
    ds = Dataset.from_dict(data)
    ds = ds.cast_column("audio", Audio(sampling_rate=16000))
    # Add input_length for group_by_length batching
    ds = ds.map(
        lambda x: {"input_length": len(x["audio"]["array"])},
        num_proc=2,
    )
    return ds


def main():
    parser = argparse.ArgumentParser(description="Prepare M-AILABS German for Moonshine fine-tuning")
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Path to de_DE/by_book directory")
    parser.add_argument("--output_dir", type=str, default="./data/mailabs_german_split",
                        help="Output path for HuggingFace DatasetDict")
    parser.add_argument("--max_hours", type=float, default=15.0,
                        help="Maximum hours of audio to include (default: 15)")
    parser.add_argument("--test_ratio", type=float, default=0.1,
                        help="Fraction of data for test set (default: 0.1)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Scanning {args.input_dir} for metadata files...")
    entries = find_metadata_files(args.input_dir)
    print(f"  Found {len(entries)} total entries")

    if not entries:
        print("ERROR: No entries found. Check --input_dir path.")
        return

    print(f"\nSelecting subset (max {args.max_hours}h)...")
    subset = create_subset(entries, args.max_hours)

    if not subset:
        print("ERROR: No valid entries after filtering.")
        return

    print(f"\nBuilding HuggingFace Dataset...")
    ds = build_dataset(subset)

    print(f"\nSplitting into train/test ({1-args.test_ratio:.0%}/{args.test_ratio:.0%})...")
    split = ds.train_test_split(test_size=args.test_ratio, seed=args.seed)
    dataset_dict = DatasetDict({
        "train": split["train"],
        "test": split["test"],
    })

    print(f"\nDataset summary:")
    print(f"  Train: {len(dataset_dict['train'])} samples")
    print(f"  Test:  {len(dataset_dict['test'])} samples")

    print(f"\nSaving to {args.output_dir}...")
    dataset_dict.save_to_disk(args.output_dir)
    print("Done!")


if __name__ == "__main__":
    main()
