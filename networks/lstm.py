"""Ishmum's three-branch LSTM for level clear-rate prediction.

From the repository root, install: python -m pip install -r requirements-lstm.txt
Smoke check: python -m networks.lstm
Tiny-batch check: python -m networks.lstm --mode tiny --batch-size 8
One pilot epoch: python -m networks.lstm --mode train --epochs 1
Full training: python -m networks.lstm --mode train --epochs 25 --batch-size 32 --lr 0.001
Tests: python -m unittest networks.test_lstm -v

Saved final checkpoint, history/test metrics, and loss plot: results_lstm/
New training runs go to unique folders in docs/lstm/runs/. Evaluate a new run
with python -m networks.evaluate_lstm --checkpoint PATH_TO_NEW_CHECKPOINT.
"""

import argparse
from contextlib import chdir
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence

from networks import data_loader


class AreaLSTM(nn.Module):
    """Read columns for a horizontal area, or rows for a vertical area."""

    def __init__(self, hidden_size=64, vertical=False):
        super().__init__()
        self.vertical = vertical
        self.cross_section = (data_loader.VERTICAL_WIDTH if vertical
                              else data_loader.HORIZONTAL_HEIGHT)
        self.lstm = nn.LSTM(
            input_size=12 * self.cross_section,
            hidden_size=hidden_size,
            batch_first=True,
        )

    def forward(self, grid, lengths):
        if grid.ndim != 4 or grid.shape[1] != 12:
            raise ValueError("Area grids must have shape [batch, 12, height, width]")

        cross_size = grid.shape[3] if self.vertical else grid.shape[2]
        if cross_size > self.cross_section:
            raise ValueError("Area cross-section exceeds the expected grid size")
        if self.vertical:
            grid = F.pad(grid, (0, self.cross_section - cross_size))
            sequence = grid.permute(0, 2, 1, 3).flatten(2)
        else:
            grid = F.pad(grid, (0, 0, 0, self.cross_section - cross_size))
            sequence = grid.permute(0, 3, 1, 2).flatten(2)

        # Packing needs CPU integer lengths, even when the LSTM runs on a GPU.
        lengths = lengths.detach().to(device="cpu", dtype=torch.long)
        if lengths.shape != (grid.shape[0],):
            raise ValueError("Expected one sequence length per area")
        if ((lengths <= 0) | (lengths > sequence.shape[1])).any():
            raise ValueError("Present areas need positive lengths within the sequence")
        packed = pack_padded_sequence(
            sequence, lengths, batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)
        return hidden[-1]  # Summary at each area's last real step, not its padding.


class LevelLSTM(nn.Module):
    """Three independent area summaries, plus the shared loader's scalar values."""

    def __init__(self, hidden_size=64, fc_hidden_size=256):
        super().__init__()
        self.overworld = AreaLSTM(hidden_size)
        self.subworld_horizontal = AreaLSTM(hidden_size)
        self.subworld_vertical = AreaLSTM(hidden_size, vertical=True)
        self.fc_layers = nn.Sequential(
            nn.Linear(3 * hidden_size + data_loader.RAW_SCALAR_COUNT, fc_hidden_size),
            nn.ReLU(),
            nn.Linear(fc_hidden_size, 1),
            nn.Sigmoid(),
        )

    def forward(self, batch, device=None):
        if device is None:
            device = next(self.parameters()).device
        scalars = batch["scalars"]
        if scalars.ndim != 2 or scalars.shape[1] != data_loader.RAW_SCALAR_COUNT:
            raise ValueError("Expected the shared loader's complete raw scalar vector")
        cols = data_loader.SIZE_COLUMNS
        overworld = self.overworld(
            batch["overworld"].to(device), scalars[:, cols["overworldWidth"]]
        )
        summaries = [overworld]

        for key, size_key, branch in (
            ("subworldHorizontal", "subworldWidth", self.subworld_horizontal),
            ("subworldVertical", "subworldHeight", self.subworld_vertical),
        ):
            grid = batch[key]
            # Channel 11 marks real area tiles; an absent branch is entirely zero.
            present = grid[:, 11].flatten(1).any(dim=1)
            summary = torch.zeros_like(overworld)
            if present.any():
                encoded = branch(
                    grid[present].to(device), scalars[:, cols[size_key]][present]
                )
                summary[present.to(device)] = encoded
            summaries.append(summary)

        features = torch.cat((*summaries, scalars.to(device)), dim=1)
        return self.fc_layers(features).reshape(-1)

    @staticmethod
    def name():
        return "LevelLSTM"


def smoke_check(device):
    batch = next(iter(data_loader.loadLstm("val", batchSize=8, numWorkers=0)))
    model = LevelLSTM().to(device)
    predictions = model(batch, device=device)
    assert predictions.shape == batch["label"].shape
    assert torch.isfinite(predictions).all()
    assert ((predictions >= 0) & (predictions <= 1)).all()

    loss = nn.BCELoss()(predictions, batch["label"].to(device))
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(grad).all().item() for grad in gradients)
    print(f"Device: {device}; parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Predictions: shape={tuple(predictions.shape)}, range={predictions.min().item():.6f} to {predictions.max().item():.6f}")
    print(f"Diagnostic BCE: {loss.item():.6f}; finite gradient tensors: {len(gradients)}")
    print("PASS: real-batch forward/backward check. No optimizer step or training run.")


def tiny_batch_check(device, batch_size, lr):
    """Check learning on one fixed training batch, not validation or test data."""
    batch = next(iter(data_loader.loadLstm("train", batchSize=batch_size, numWorkers=0)))
    model = LevelLSTM().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    labels = batch["label"].to(device)
    losses = []
    for step in range(101):
        optimizer.zero_grad()
        loss = F.binary_cross_entropy(model(batch, device=device), labels)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite tiny-batch loss")
        losses.append(loss.item())
        if step % 25 == 0:
            print(f"Tiny batch, step {step}/100: BCE={loss.item():.6f}", flush=True)
        if step < 100:
            loss.backward()
            optimizer.step()

    # Soft clear-rate targets have a nonzero minimum BCE: their target entropy.
    target_entropy = F.binary_cross_entropy(labels, labels).item()
    if losses[-1] >= losses[0]:
        raise RuntimeError("Tiny-batch loss did not decrease; inspect scales and gradients")
    return {"steps": 100, "levels": len(labels),
            "parameters": sum(p.numel() for p in model.parameters()), "initial_bce": losses[0],
            "final_bce": losses[-1], "target_entropy": target_entropy,
            "loss_history": losses}


def save_pilot_plot(train_losses, validation_losses, path):
    """The shared line-only plot hides single-epoch points; leave it untouched."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([1], train_losses, "o", label="Train")
    ax.plot([1], validation_losses, "o", label="Validation")
    ax.set(xlabel="Epoch", ylabel="Batch-average BCE", title="One-epoch LSTM pilot", xticks=[1])
    ax.legend()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    from networks.check_lstm_data import select_device

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "tiny", "train"), default="smoke")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("epochs, batch-size, and lr must be positive")

    random.seed(444)
    np.random.seed(444)
    torch.manual_seed(444)
    device = select_device()
    if args.mode == "smoke":
        smoke_check(device)
        return

    # Unique folders keep the team's relative-path outputs from overwriting a run.
    root = Path(__file__).resolve().parent.parent
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = root / "docs" / "lstm" / "runs" / f"{stamp}_{args.mode}"
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f"Device: {device}; outputs: {run_dir}", flush=True)
    started = time.perf_counter()
    results = {"mode": args.mode, "seed": 444, "device": str(device),
               "torch_version": torch.__version__, "batch_size": args.batch_size,
               "learning_rate": args.lr}

    if args.mode == "tiny":
        results.update(tiny_batch_check(device, args.batch_size, args.lr))
    else:
        import matplotlib
        matplotlib.use("Agg")
        from networks.training_utils import train_network

        train = data_loader.loadLstm("train", batchSize=args.batch_size, numWorkers=0)
        valid = data_loader.loadLstm("val", batchSize=args.batch_size, numWorkers=0)
        model = LevelLSTM().to(device)
        results.update(epochs=args.epochs, train_levels=len(train.dataset),
                       validation_levels=len(valid.dataset),
                       parameters=sum(p.numel() for p in model.parameters()))
        with chdir(run_dir):
            train_history, val_history, _ = train_network(
                model, train, valid, device, epochs=args.epochs, lr=args.lr)
            if args.epochs == 1:
                save_pilot_plot(train_history, val_history, "pilot_loss_points.png")
            checkpoint = Path(f"{model.name()}_{args.epochs}_{args.lr}.pt")
            model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
            model.eval()
            with torch.no_grad():
                predictions = model(next(iter(valid)), device=device)
            assert torch.isfinite(predictions).all()
            results["checkpoint_reload_passed"] = True
        # Shared BCE history is an unweighted mean of batch losses, not per-level BCE.
        results["loss_aggregation"] = "shared helper: mean of batch-mean BCE losses"

    if device.type == "mps":
        torch.mps.synchronize()
        results["mps_allocated_mib_at_end"] = torch.mps.current_allocated_memory() / 1024**2
        results["mps_driver_mib_at_end"] = torch.mps.driver_allocated_memory() / 1024**2
    results["elapsed_seconds"] = time.perf_counter() - started
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        results["peak_process_rss_mib"] = rss / (1024**2 if sys.platform == "darwin" else 1024)
    except ImportError:  # Windows can still train with CUDA; only this memory statistic is unavailable.
        results["peak_process_rss_mib"] = None
    with (run_dir / "run_summary.json").open("w") as file:
        json.dump(results, file, indent=2)
    print(f"PASS: {args.mode} completed in {results['elapsed_seconds']:.1f}s; test split untouched.")


if __name__ == "__main__":
    main()
