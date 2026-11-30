"""Variable-size CNN for predicting Super Mario Maker 2 clear rate.

Run from the repository root: python -m networks.cnn_pooling
"""
import argparse
import json
import random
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

    @staticmethod
    def mask(x, heights, widths):
        rows = torch.arange(x.shape[2], device=x.device)[None, :, None]
        cols = torch.arange(x.shape[3], device=x.device)[None, None, :]
        return ((rows < heights[:, None, None]) &
                (cols < widths[:, None, None])).unsqueeze(1)

    @staticmethod
    def pooled_size(sizes):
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
        # Missing areas yield an exactly zero 64-feature vector.
        return x.sum(dim=(2, 3)) / valid.sum(dim=(2, 3)).clamp_min(1)


class LevelCnnPooling(nn.Module):
    def __init__(self, scalarInputs=data_loader.RAW_SCALAR_COUNT, improved=False):
        super().__init__()
        self.improved = improved
        self.overworld = AreaBlock()
        self.subworldHorizontal = AreaBlock()
        self.subworldVertical = AreaBlock()
        self.scalarBlock = nn.Sequential(nn.Linear(scalarInputs, 64), nn.ReLU())
        layers = [nn.Linear(256, 128), nn.ReLU()]
        if improved:
            layers.append(nn.Dropout(0.1))
        self.fullyConnected = nn.Sequential(*layers, nn.Linear(128, 1), nn.Sigmoid())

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

        # Scale continuous metadata only; keep true dimensions untouched for masking.
        if self.improved:
            scalars = scalars.clone()
            for index, scale in {11: 168, 12: 168, 16: 3, 33: 168, 34: 168, 38: 3,
                                 142: 100, 148: 500, 149: 2,
                                 150: 240, 151: 168, 152: 240, 153: 168}.items():
                scalars[:, index] /= scale
        features.append(self.scalarBlock(scalars))
        return self.fullyConnected(torch.cat(features, dim=1)).reshape(-1)

    def name(self):
        return 'LevelCnnPoolingImproved' if self.improved else 'LevelCnnPooling'


def fixRandomSeed(seed=444):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--improved', action='store_true', help='Scale metadata, use dropout and decay learning rate')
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
    test = data_loader.loadCnnPooling('test', **kwargs)

    network = LevelCnnPooling(improved=args.improved).to(device)
    train_network(network, train, validation, device, epochs=args.epochs, lr=args.lr,
                  scheduler=args.improved, weight_decay=1e-5 if args.improved else 0.0)
    checkpoint = f'{network.name()}_{args.epochs}_{args.lr}.pt'
    network.load_state_dict(torch.load(checkpoint, map_location=device))
    losses, r2, metrics = evaluate_model(network, test, device, return_metrics=True)
    print(f'Mean testing loss: {np.mean(losses)}, Test R^2: {r2}')
    print(f'Test MAE: {metrics["mae"]:.4f}, RMSE: {metrics["rmse"]:.4f}, within 5pp: {metrics["within_5pp"]:.1%}')
    print(f'Test BCE (sample weighted): {metrics["bce"]:.4f}, ideal BCE: {metrics["ideal_bce"]:.4f}')
    with open(checkpoint.replace(".pt", "_test.json"), "w") as file:
        json.dump(metrics, file, indent=4)


if __name__ == '__main__':
    main()
