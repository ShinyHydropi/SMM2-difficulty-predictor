"""Evaluate a validation-selected LSTM checkpoint and training-mean baseline.

Run once after selection: python -m networks.evaluate_lstm --checkpoint PATH
No training, tuning, or shared-code changes occur here.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

from networks import data_loader
from networks.check_lstm_data import select_device
from networks.lstm import LevelLSTM


def regression_metrics(predictions, targets):
    """Per-level metrics, including the partial batch, calculated on CPU in float64."""
    predictions = torch.as_tensor(predictions).detach().cpu().double()
    targets = torch.as_tensor(targets).detach().cpu().double()
    if predictions.ndim != 1 or predictions.shape != targets.shape or not targets.numel():
        raise ValueError("Expected matching, nonempty, one-dimensional predictions and targets")
    for values in (predictions, targets):
        if not torch.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
            raise ValueError("Clear rates must be finite fractions between 0 and 1")
    residuals = predictions - targets
    ss_total = (targets - targets.mean()).square().sum().item()
    return {
        "bce": F.binary_cross_entropy(predictions, targets).item(),
        "mae": residuals.abs().mean().item(),
        "rmse": residuals.square().mean().sqrt().item(),
        "r2": 1 - residuals.square().sum().item() / ss_total if ss_total > 0 else None,
    }


def predict(model, loader, device):
    predictions, targets = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            predictions.append(model(batch, device=device).cpu())
            targets.append(batch["label"].cpu())
    predictions, targets = torch.cat(predictions), torch.cat(targets)
    if len(targets) != len(loader.dataset):
        raise RuntimeError("Evaluation did not cover every retained level")
    return predictions, targets


def file_hash(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file() or args.batch_size < 1:
        parser.error("Provide an existing checkpoint and positive batch size")
    output = checkpoint.parent / "evaluation.json"
    saved_predictions = checkpoint.parent / "evaluation_predictions.npz"
    if output.exists() or saved_predictions.exists():
        parser.error("Evaluation already exists; inspect saved results rather than rerunning test evaluation")

    # Select the checkpoint using validation history before touching the test loader.
    history = json.loads(checkpoint.with_suffix(".json").read_text())
    best_epoch = int(history["best epoch"])
    if best_epoch != int(np.argmin(history["val_loss_history"])):
        raise ValueError("Checkpoint history does not identify the minimum validation loss")
    device = select_device()
    model = LevelLSTM().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    train = data_loader.loadLstm("train", batchSize=args.batch_size, numWorkers=0)
    training_mean = float(train.dataset.labels.mean(dtype=np.float64))
    results = {
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": file_hash(checkpoint),
        "selection": "minimum shared batch-average validation BCE; no test-based selection",
        "selected_epoch_one_based": best_epoch + 1,
        "selected_validation_bce_shared": history["best validation loss"],
        "device": str(device), "batch_size": args.batch_size,
        "torch_version": torch.__version__,
        "parameters": sum(p.numel() for p in model.parameters()),
        "cache_version": data_loader.CACHE_VERSION,
        "training_levels": len(train.dataset),
        "training_mean_clear_rate": training_mean,
        "metric_units": "clear-rate fractions, not percentages; metrics averaged per level",
    }
    arrays = {}
    for split in ("val", "test"):
        loader = data_loader.loadLstm(split, batchSize=args.batch_size, numWorkers=0)
        predictions, targets = predict(model, loader, device)
        baseline = torch.full(targets.shape, training_mean, dtype=torch.float64)
        source_rows = pq.ParquetFile(data_loader.DATA_DIR / f"{split}.parquet").metadata.num_rows
        results[split] = {
            "source_rows": source_rows, "evaluated_levels": len(targets),
            "skipped_rows": source_rows - len(targets),
            "model": regression_metrics(predictions, targets),
            "training_mean_baseline": regression_metrics(baseline, targets),
        }
        arrays[f"{split}_predictions"] = predictions.numpy()
        arrays[f"{split}_targets"] = targets.numpy()
        print(split, json.dumps(results[split]), flush=True)

    root = Path(__file__).resolve().parent.parent
    results["source_sha256"] = {name: file_hash(root / name) for name in (
        "networks/lstm.py", "networks/evaluate_lstm.py", "networks/data_loader.py", "networks/training_utils.py",
        "data_processing/encoding.py", "level.py",
        "data_processing/mm2_subset/train.parquet", "data_processing/mm2_subset/val.parquet",
        "data_processing/mm2_subset/test.parquet",
    )}
    np.savez(saved_predictions, **arrays)
    with output.open("w") as file:
        json.dump(results, file, indent=2, allow_nan=False)
    print(f"Saved final evaluation: {output}. Do not tune this model against the test results.")


if __name__ == "__main__":
    main()
