import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import networks.data_loader
from networks.gru import LevelGRU
from networks.training_utils import evaluate_model

# device = torch.device("cuda:0")
device = torch.device("cpu")
net = LevelGRU().to(device)
path = Path(__file__).resolve().parent.parent / "results_gru" / "LevelGRU_200_0.0001.pt"
net.load_state_dict(torch.load(path, map_location=device))
net.eval()

test_loader = networks.data_loader.loadGru("test")
losses, r2 = evaluate_model(net, test_loader, device)
print(f"test loss: {sum(losses) / len(losses):.4f}, test R^2: {r2:.4f}")