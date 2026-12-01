"""
Build a train/val/test Parquet subset of the Mario Maker 2 level dataset
    - First step of the data pipeline (build_subset.py, then encoding.py and networks/data_loader.py at training time)
    - Splits come from hashing each level's data_id (deterministic, same level always lands in the same split)
    - Rows are filtered on attempts before the seeded stream shuffle and the --max-levels cutoff (saved subset is a random sample)
    - clear_rate is stored as clears / attempts (0 to 1), not the dataset's percent column
    - Levels whose clear condition level.py misreads are dropped (about 8% of levels, see hasKnownClearCondition)
    - Edit KEEP_COLUMNS to keep other fields
    - Run it from the repo root with:
        python -m data_processing.build_subset --max-levels 100000 --min-attempts 500
    - Reload later with:
        from datasets import load_dataset
        ds = load_dataset("parquet", data_files={
            "train": "data_processing/mm2_subset/train.parquet",
            "val": "data_processing/mm2_subset/val.parquet",
            "test": "data_processing/mm2_subset/test.parquet"
        })
"""

# ---------------------------------
# Imports
# ---------------------------------

# Libraries
import argparse
import hashlib
import json
import os
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset

# Project
from level import Level
from .encoding import parse




# ---------------------------------
# Constants
# ---------------------------------

DATASET = "TheGreatRambler/mm2_level"
KEEP_COLUMNS = ["data_id", "clear_rate", "attempts", "clears", "gamestyle", "level_data"]  # level_data is the raw bytes (the heavy part)
OUTPUT_DIR = Path(__file__).resolve().parent / "mm2_subset"  # Default --out-dir
SPLITS = ("train", "val", "test")
PROGRESS_EVERY = 10_000  # Rows between progress prints




# ---------------------------------
# hasUsableCounts
# ---------------------------------

def hasUsableCounts(row, minAttempts):
    """
    True if a row has enough attempts for a stable clear rate and every field the subset needs

    Args:
        row: Dataset row
        minAttempts: Fewest attempts a level can have
    """
    if (row["attempts"] is None or row["attempts"] < minAttempts):
        return False

    return (row["clears"] is not None and row["level_data"] is not None)




# ---------------------------------
# hasKnownClearCondition
# ---------------------------------

def hasKnownClearCondition(row):
    """
    True if level.py reads the level's clear condition as one of the 94 known ones

    level.py reads the ID as a signed int but the known IDs are unsigned, so any ID above 2,147,483,647 comes back as a plain negative int
    Every dropped level has a known clear condition once its ID is read as unsigned (about 8% of levels)

    Args:
        row: Dataset row with level_data
    """
    return isinstance(parse(row).clear_condition, Level.ClearCondition)




# ---------------------------------
# assignSplit
# ---------------------------------

def assignSplit(dataId, seed, trainFraction, valFraction):
    """
    Deterministically map a level to train, val, or test with a stable hash

    Args:
        dataId: The level's data_id
        seed: Hash salt (changing it reshuffles every split)
        trainFraction: Share of levels that go to train
        valFraction: Share of levels that go to val (test gets the rest)
    """
    digest = hashlib.md5(f"{seed}-{dataId}".encode()).hexdigest()
    uniform = int(digest[:8], 16) / 0xFFFFFFFF  # Uniform in [0, 1]
    if (uniform < trainFraction):
        return "train"
    if (uniform < trainFraction + valFraction):
        return "val"

    return "test"




# ---------------------------------
# writeRows
# ---------------------------------

def writeRows(parquetWriter, rows, path):
    """
    Append buffered rows to a split's Parquet file

    Args:
        parquetWriter: The split's open pq.ParquetWriter, or None before its first write
        rows: Buffered rows (list of dicts)
        path: The split's Parquet file

    Returns:
        The split's writer (opened on the first write, since the first rows fix the file's schema)
    """
    if (len(rows) == 0):
        return parquetWriter

    table = pa.Table.from_pylist(rows)
    if (parquetWriter is None):
        parquetWriter = pq.ParquetWriter(path, table.schema)
    parquetWriter.write_table(table)

    return parquetWriter




# ---------------------------------
# main
# ---------------------------------

def main():
    """
    Stream the dataset, keep the qualifying levels, and write the splits and metadata.json

    Raises:
        ValueError: If train and val fractions don't leave room for test
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--max-levels", type=int, default=100_000, help="Total levels to keep across all splits")
    parser.add_argument("--min-attempts", type=int, default=500, help="Drop levels with fewer attempts (clear rate is noisy)")
    parser.add_argument("--train-frac", type=float, default=0.8)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--shuffle-buffer",
        type=int,
        default=5_000,
        help="Streaming shuffle buffer size (larger is more random but uses more RAM and starts slower)"
    )
    parser.add_argument("--chunk-size", type=int, default=2_000, help="Rows buffered in memory before writing to disk")
    args = parser.parse_args()

    trainAndVal = args.train_frac + args.val_frac
    if (trainAndVal <= 0 or trainAndVal >= 1):
        raise ValueError("train-frac + val-frac must be between 0 and 1")

    os.makedirs(args.out_dir, exist_ok=True)
    minAttempts = max(args.min_attempts, 1)  # Clear rate divides by attempts

    dataset = load_dataset(DATASET, split="train", streaming=True)

    # Filtering before the shuffle (the buffer then holds only qualifying rows, not the ~96% that get dropped)
    dataset = dataset.filter(hasUsableCounts, fn_kwargs={"minAttempts": minAttempts})

    # Shuffling before the max-levels cutoff (the kept levels are a random sample, not the first ones)
    # Streaming shuffle is approximate (samples from a buffer and shuffles shard order)
    dataset = dataset.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)

    # Per-split output file, row buffer, writer (opened on the first write), and row count
    paths = {}
    buffers = {}
    parquetWriters = {}
    counts = {}
    for name in SPLITS:
        paths[name] = os.path.join(args.out_dir, f"{name}.parquet")
        buffers[name] = []
        parquetWriters[name] = None
        counts[name] = 0

    kept = 0
    dropped = 0
    try:
        for row in dataset:
            if (not hasKnownClearCondition(row)):
                dropped += 1
                continue

            row["clear_rate"] = row["clears"] / row["attempts"]  # Replacing the dataset's percent column
            split = assignSplit(row["data_id"], args.seed, args.train_frac, args.val_frac)

            keptRow = {}
            for column in KEEP_COLUMNS:
                keptRow[column] = row.get(column)
            buffers[split].append(keptRow)
            counts[split] += 1

            # Writing a split's rows to disk once its buffer is full
            if (len(buffers[split]) >= args.chunk_size):
                parquetWriters[split] = writeRows(parquetWriters[split], buffers[split], paths[split])
                buffers[split] = []

            kept += 1
            if (kept % PROGRESS_EVERY == 0):
                print(f"kept {kept:,}", flush=True)
            if (kept >= args.max_levels):
                break
    finally:
        # Writing what's left and closing every file
        for name in SPLITS:
            parquetWriters[name] = writeRows(parquetWriters[name], buffers[name], paths[name])
            if (parquetWriters[name] is not None):
                parquetWriters[name].close()

    metadata = {
        "dataset": DATASET,
        "kept": kept,
        "dropped_misread_clear_condition": dropped,
        "counts": counts,
        "min_attempts": minAttempts,
        "fractions": {"train": args.train_frac, "val": args.val_frac, "test": 1 - args.train_frac - args.val_frac},
        "seed": args.seed,
        "shuffle_buffer": args.shuffle_buffer,
        "columns": KEEP_COLUMNS
    }
    with open(os.path.join(args.out_dir, "metadata.json"), "w") as file:
        json.dump(metadata, file, indent=2)

    print(f"\nDone. Kept {kept:,} levels (dropped {dropped:,} with a misread clear condition).")
    print(f"Split sizes: {counts}")
    print(f"Saved to: {args.out_dir}/")


if (__name__ == "__main__"):
    main()