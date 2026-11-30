"""Part 1 readiness check. Run: python -m networks.check_lstm_data

Uses the shared raw cache for training/validation only. No model is trained,
and no test cache is built. The first run can take time to encode the levels.
"""

import shutil
import time

import numpy as np
import pyarrow.parquet as pq
import torch

from networks import data_loader


def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def check_split(split, device):
    started = time.perf_counter()
    source_rows = pq.ParquetFile(data_loader.DATA_DIR / f"{split}.parquet").metadata.num_rows
    loader = data_loader.loadLstm(split, batchSize=8, numWorkers=0)
    dataset = loader.dataset
    assert len(dataset) > 0, f"{split}: no usable levels"
    assert dataset.scalars.shape == (len(dataset), data_loader.RAW_SCALAR_COUNT)
    assert np.isfinite(dataset.scalars).all(), f"{split}: non-finite scalar"
    assert np.isfinite(dataset.labels).all(), f"{split}: non-finite label"
    assert ((dataset.labels >= 0) & (dataset.labels <= 1)).all(), f"{split}: invalid clear rate"
    assert (dataset.shapes > 0).all(), f"{split}: empty cached grid"

    sizes = dataset.scalars[:, data_loader.BASE_SCALAR_COUNT:]
    assert (sizes >= 0).all() and np.equal(sizes, np.floor(sizes)).all()
    assert (sizes[:, :2] > 0).all(), f"{split}: empty overworld"
    assert ((sizes[:, 2] == 0) == (sizes[:, 3] == 0)).all()
    assert (dataset.shapes[:, :2, 1] <= data_loader.HORIZONTAL_HEIGHT).all()
    assert (dataset.shapes[:, 2, 2] <= data_loader.VERTICAL_WIDTH).all()

    batch = next(iter(loader))
    batch_size = len(batch["label"])
    assert batch["scalars"].shape == (batch_size, data_loader.RAW_SCALAR_COUNT)
    presence = {}
    print(f"\n{split}: source={source_rows}, usable={len(dataset)}, skipped={source_rows - len(dataset)}")
    print(f"  label range across cache: {dataset.labels.min():.6f} to {dataset.labels.max():.6f}")
    print(f"  scalars: {tuple(batch['scalars'].shape)}, {batch['scalars'].dtype}")
    print(f"  first batch sizes [OW width, OW height, SW width, SW height]: {batch['scalars'][:, -4:].tolist()}")

    for key in data_loader.GRID_KEYS:
        grid = batch[key]
        assert grid.ndim == 4 and grid.shape[:2] == (batch_size, 12)
        assert grid.dtype == torch.float32 and torch.isfinite(grid).all()
        assert ((grid >= 0) & (grid <= 1)).all(), f"{split}/{key}: invalid grid value"
        present = grid.flatten(1).any(dim=1)
        presence[key] = present

        vertical = key == "subworldVertical"
        size_key = "subworldHeight" if vertical else "subworldWidth"
        if key == "overworld":
            size_key = "overworldWidth"
            assert present.all(), f"{split}: missing overworld"
        lengths = batch["scalars"][:, data_loader.SIZE_COLUMNS[size_key]][present]
        sequence_axis = 2 if vertical else 3
        assert ((lengths > 0) & (lengths <= grid.shape[sequence_axis])).all()

        # Exercise a real batch transfer and operation on the selected device.
        assert torch.isfinite(grid.to(device).sum()).item()
        print(f"  {key}: {tuple(grid.shape)}, present={int(present.sum())}/{batch_size}, lengths={lengths.tolist()}")

    assert not (presence["subworldHorizontal"] & presence["subworldVertical"]).any()
    assert torch.isfinite(batch["scalars"].to(device).sum()).item()
    assert torch.isfinite(batch["label"].to(device).sum()).item()
    cache_dir = data_loader.getCacheDir(data_loader.DATA_DIR, split, padded=False)
    cache_bytes = sum(path.stat().st_size for path in cache_dir.iterdir() if path.is_file())
    print(f"  raw cache: {cache_bytes / 1024**2:.1f} MiB; check took {time.perf_counter() - started:.1f}s")


def main():
    device = select_device()
    print(f"PyTorch {torch.__version__}; device={device}", flush=True)
    free_bytes = shutil.disk_usage(data_loader.DATA_DIR).free
    # Conservative bound: all three maximum-size grids, float16, for both splits.
    rows = sum(pq.ParquetFile(data_loader.DATA_DIR / f"{split}.parquet").metadata.num_rows
               for split in ("train", "val"))
    estimated_bytes = rows * 12 * (2 * 27 * 240 + 168 * 48) * 2
    print(f"Free disk: {free_bytes / 1024**3:.1f} GiB; raw-cache upper estimate: {estimated_bytes / 1024**3:.1f} GiB", flush=True)
    if free_bytes < estimated_bytes + 1024**3:
        raise RuntimeError("Not enough free disk for raw caches plus 1 GiB of headroom")

    for split in ("train", "val"):
        check_split(split, device)
    print("\nPASS: Part 1 data checks complete. No training or test evaluation performed.")


if __name__ == "__main__":
    main()
