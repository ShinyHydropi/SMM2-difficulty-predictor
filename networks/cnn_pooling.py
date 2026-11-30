"""Variable-size CNN for predicting Super Mario Maker 2 clear rate.

Run from the repository root: python -m networks.cnn_pooling
"""
import argparse
import json
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from networks import data_loader
from networks.training_utils import train_network, evaluate_model


class AreaBlock(nn.Module):
    """Two convolution/max-pool stages and padding-aware global average pooling."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(12, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def mask(self, x, heights, widths):
        rows = torch.arange(x.shape[2], device=x.device)[None, :, None]
        cols = torch.arange(x.shape[3], device=x.device)[None, None, :]
        return ((rows < heights[:, None, None]) &
                (cols < widths[:, None, None])).unsqueeze(1)

    def pooled_size(self, sizes):
        # Preserve one cell for unusually short, nonempty areas; absent areas stay zero.
        return torch.where(sizes > 0, (sizes // 2).clamp_min(1), 0)

    def forward(self, x, heights, widths):
        heights = heights.long()
        widths = widths.long()
        # The loader's missing-area placeholders can be one tile wide or tall.
        x = F.pad(x, (0, max(0, 4 - x.shape[3]), 0, max(0, 4 - x.shape[2])))
        x = x * self.mask(x, heights, widths)

        for conv in (self.conv1, self.conv2):
            x = F.relu(conv(x))
            # Remove activations in padding before they reach the next layer.
            x = x * self.mask(x, heights, widths)
            x = self.pool(x)
            heights = self.pooled_size(heights)
            widths = self.pooled_size(widths)
            valid = self.mask(x, heights, widths)
            x = x * valid

        # Equivalent to global average pooling over each area's valid cells only.
        # Missing areas yield an exactly zero feature vector.
        return x.sum(dim=(2, 3)) / valid.sum(dim=(2, 3)).clamp_min(1)


class LevelCnnPooling(nn.Module):
    def __init__(self, scalarInputs=data_loader.RAW_SCALAR_COUNT):
        super().__init__()
        self.overworld = AreaBlock()
        self.subworldHorizontal = AreaBlock()
        self.subworldVertical = AreaBlock()
        self.scalarBlock = nn.Sequential(nn.Linear(scalarInputs, 64), nn.ReLU())
        # Three 64-feature area vectors and one 64-feature metadata vector.
        self.fullyConnected = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x, device):
        scalars = x['scalars'].to(device)
        cols = data_loader.SIZE_COLUMNS
        ow_h = scalars[:, cols['overworldHeight']]
        ow_w = scalars[:, cols['overworldWidth']]
        sub_h = scalars[:, cols['subworldHeight']]
        sub_w = scalars[:, cols['subworldWidth']]

        ow = self.overworld(x['overworld'].to(device), ow_h, ow_w)
        features = [ow]
        for key, branch in (('subworldHorizontal', self.subworldHorizontal),
                            ('subworldVertical', self.subworldVertical)):
            grid = x[key].to(device)
            # Channel 11 (IN_BOUNDS) distinguishes present areas from placeholders.
            present = grid[:, 11].flatten(1).any(dim=1)
            features.append(branch(grid, sub_h * present, sub_w * present))

        features.append(self.scalarBlock(scalars))
        return self.fullyConnected(torch.cat(features, dim=1)).reshape(-1)

    def name(self):
        return 'LevelCnnPooling'


def fixRandomSeed(seed=444):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--data-dir', type=Path, default=data_loader.DATA_DIR)
    args = parser.parse_args()
    fixRandomSeed()
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'PyTorch device: {device}')
    kwargs = dict(batchSize=args.batch_size, dataDir=args.data_dir, numWorkers=args.num_workers)
    train = data_loader.loadCnnPooling('train', **kwargs)
    validation = data_loader.loadCnnPooling('val', **kwargs)
    network = LevelCnnPooling().to(device)
    print(f'Model: {network.name()}')
    train_network(network, train, validation, device, epochs=args.epochs, lr=args.lr)
    test = data_loader.loadCnnPooling('test', **kwargs)
    checkpoint = f'{network.name()}_{args.epochs}_{args.lr}.pt'
    network.load_state_dict(torch.load(checkpoint, map_location=device))
    losses, r2, metrics = evaluate_model(network, test, device, return_metrics=True)
    print("\nTest Results (best validation checkpoint)")
    print("-" * 56)
    print("Key metrics")
    print(f'  Mean Test BCE : {np.mean(losses):.4f}')
    print(f'  Test R²       : {r2:.4f}')
    print(f'  Test MAE      : {metrics["mae"]:.4f} ({metrics["mae"] * 100:.2f} percentage points)')
    print("\nAdditional metrics")
    print(f'  Test RMSE     : {metrics["rmse"]:.4f}')
    print(f'  Within 5pp    : {metrics["within_5pp"]:.1%}')
    print(f'  Weighted BCE  : {metrics["bce"]:.4f}')
    print(f'  Ideal BCE     : {metrics["ideal_bce"]:.4f}')
    print("-" * 56)
    with open(checkpoint.replace(".pt", "_test.json"), "w") as file:
        json.dump(metrics, file, indent=4)

    # Keep the original experiment plots and save clearly named final copies.
    prefix = Path(checkpoint).stem
    finalPlots = {
        f"{prefix}.png": "cnn_pooling_final_loss.png",
        f"{prefix}_r2.png": "cnn_pooling_final_r2.png",
        f"{prefix}_mae.png": "cnn_pooling_final_mae.png"
    }
    print("\nFinal plots:")
    for source, destination in finalPlots.items():
        shutil.copyfile(source, destination)
        print(f"  {destination}")


if __name__ == '__main__':
    main()
