"""
Padded CNN for predicting a level's clear rate
    - Overworld, horizontal subworld, and vertical subworld each go through their own residual network
    - Every area is zero-padded to the max size (27 x 240 horizontal, 168 x 48 vertical)
    - Run from the repo root with:
        python networks/cnn_padding.py
"""

# ---------------------------------
# Imports
# ---------------------------------

# Repo root on the path (running as a script)
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Libraries
import random
import numpy as np
import torch
import torch.nn as nn

# Project
import networks.data_loader
from networks.training_utils import train_network, evaluate_model




# ---------------------------------
# Device
# ---------------------------------

def chooseDevice():
    """Select and report the training device in the main process only."""
    chooseRandomGpu = True
    if (torch.cuda.is_available()):
        gpuIndex = 0
        if (chooseRandomGpu):
            gpuIndex = torch.randint(0, torch.cuda.device_count(), (1,)).item()
        device = torch.device("cuda:{}".format(gpuIndex))
        print("PyTorch is using GPU {}!".format(device))
    else:
        device = torch.device("cpu")
        print("PyTorch is NOT using GPU!")
    return device




# ---------------------------------
# fixRandomSeed
# ---------------------------------

def fixRandomSeed(seed=0):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)




# ---------------------------------
# ResidualBlock
# ---------------------------------

class ResidualBlock(nn.Module):
    """
    Batch normalization, ReLU, and 3 x 3 convolution (twice), plus a shortcut
        - Downsample halves height and width (stride 2 in the first convolution)
        - Shortcut adds the input to the block output (through a 1 x 1 convolution when the size changes)
    """

    def __init__(self, inChannels, outChannels, downsample=False):
        super().__init__()

        if (downsample):
            stride = 2
            self.shortcut = nn.Conv2d(inChannels, outChannels, kernel_size=1, stride=2)
        else:
            stride = 1
            self.shortcut = nn.Identity()

        self.block = nn.Sequential(
            nn.BatchNorm2d(inChannels),
            nn.ReLU(),
            nn.Conv2d(inChannels, outChannels, kernel_size=3, padding=1, stride=stride),
            nn.BatchNorm2d(outChannels),
            nn.ReLU(),
            nn.Conv2d(outChannels, outChannels, kernel_size=3, padding=1, stride=1)
        )

    def forward(self, x):
        return self.block(x) + self.shortcut(x)




# ---------------------------------
# AreaBlock
# ---------------------------------

class AreaBlock(nn.Module):
    """Convolutional layers for one padded area, flattened at the end"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(12, 16, kernel_size=3, padding=1, stride=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),  # Halves height and width

            # Stage 1
            ResidualBlock(16, 16),
            ResidualBlock(16, 16),

            # Stage 2
            ResidualBlock(16, 32, downsample=True),
            ResidualBlock(32, 32),

            # Stage 3
            ResidualBlock(32, 64, downsample=True),
            ResidualBlock(64, 64),

            # Stage 4
            ResidualBlock(64, 128, downsample=True),
            ResidualBlock(128, 128),

            nn.Conv2d(128, 16, kernel_size=1, padding=0, stride=1),
            nn.ReLU(),
            nn.Flatten()
        )

    def forward(self, x):
        return self.net(x)




# ---------------------------------
# LevelCnnPadding
# ---------------------------------

class LevelCnnPadding(nn.Module):
    """Three area blocks, then fully connected layers on their outputs and the scalars"""

    def __init__(self, hiddenSize=256, scalarInputs=networks.data_loader.BASE_SCALAR_COUNT):
        super().__init__()
        self.overworld = AreaBlock()
        self.subworldHorizontal = AreaBlock()
        self.subworldVertical = AreaBlock()

        # Flattened sizes are 480 per horizontal area (16 x 2 x 15) and 528 for the vertical one (16 x 11 x 3)
        self.fullyConnected = nn.Sequential(
            nn.Linear(480 + 480 + 528 + scalarInputs, hiddenSize),
            nn.ReLU(),
            nn.Linear(hiddenSize, 1),
            nn.Sigmoid()
        )

    def forward(self, x, device):
        overworld = self.overworld(x["overworld"].to(device))
        subworldHorizontal = self.subworldHorizontal(x["subworldHorizontal"].to(device))  # Input is all zeros if the level has none
        subworldVertical = self.subworldVertical(x["subworldVertical"].to(device))

        features = torch.cat((x["scalars"].to(device), overworld, subworldHorizontal, subworldVertical), dim=1)
        return self.fullyConnected(features).reshape(-1)

    def name(self):
        return "LevelCnnPadding"




# ---------------------------------
# Training
# ---------------------------------

if (__name__ == "__main__"):
    device = chooseDevice()
    train = networks.data_loader.loadCnnPadding("train")
    validation = networks.data_loader.loadCnnPadding("val")
    test = networks.data_loader.loadCnnPadding("test")

    for learningRate, epochs in [(1e-3, 25), (1e-4, 50)]:
        print(f"Learning rate: {learningRate}, Epochs: {epochs}")
        fixRandomSeed(444)

        network = LevelCnnPadding().to(device=device)
        train_network(network, train, validation, device, epochs=epochs, lr=learningRate)

        network.load_state_dict(torch.load(f"{network.name()}_{epochs}_{learningRate}.pt"))  # Epoch with the lowest validation loss
        losses, r2 = evaluate_model(network, test, device)
        print(f"Mean testing loss: {np.mean(losses)}, Test R^2: {r2}")
