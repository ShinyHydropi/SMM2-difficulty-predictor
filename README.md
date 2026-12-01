![Super Mario Maker 2 banner](supermariomaker.avif)

# [Super Mario Maker 2 Clear Rate Predictor](https://github.com/ShinyHydropi/SMM2-difficulty-predictor/tree/main)

CSE 330 final project. Four networks predict a Super Mario Maker 2 level's clear rate (clears divided by attempts) from its level file. The source is the [TheGreatRambler/mm2_level dataset](https://huggingface.co/datasets/TheGreatRambler/mm2_level). The models share the same encoded train, validation, and test splits.

## Results

R² measures how much variation in clear rate a model explains on the 799 encoded test levels (1 is perfect; 0 is equivalent to predicting the test mean). The best epoch is selected by the lowest validation loss, then its checkpoint is evaluated on the test split.

| Network | Member | Learning rate / epochs | Best epoch | Validation R² | Test R² | Parameters |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Padded CNN | Avery | 0.001 / 25 | 10 | 0.483 | 0.478 | 2,531,937 |
| GRU | Freddy | 0.0001 / 200 | 30 | 0.499 | 0.528 | 219,169 |
| LSTM | Ishmum | 0.001 / 25 | 9 | 0.324 | 0.435 | 453,121 |
| CNN Pooling | Ahmed | 0.001 / 25 | 20 | 0.552 | 0.562* | 108,897 |

The CNN Pooling validation score and best epoch come from [its saved results](results_cnn_pooling/LevelCnnPooling_25_0.001.json). The [loss plot](results_cnn_pooling/cnn_pooling_final_loss.png) shows its training and validation curves. Checkpoints, histories, and plots for the other networks are in `results_cnn_padding/`, `results_gru/`, and `results_lstm/`.

## Setup

Use Python 3.11 or newer (Python 3.12 is recommended). The LSTM uses `contextlib.chdir`, which requires Python 3.11. Run all commands from the repository root.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Windows Git Bash

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### macOS and Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check `python --version` after activation to confirm it is 3.11 or newer. If the system's default Python is older, create the environment with an installed newer interpreter (for example, `python3.12 -m venv .venv`).

`requirements.txt` includes the packages imported by all four models, shared data loading and training code, and dataset preparation (`torch`, `numpy`, `pyarrow`, `kaitaistruct`, `matplotlib`, `tqdm`, and `datasets`, plus its dependencies). It selects the CUDA 13.0 PyTorch wheel on Windows/Linux and the native PyTorch wheel on macOS. The models select CPU when CUDA is unavailable; the LSTM can also select Apple's MPS device. `requirements-lstm.txt` is a smaller, separately validated LSTM environment; it does not include the dataset download package.

## Data and first-run behavior

The repository includes `data_processing/mm2_subset/train.parquet`, `val.parquet`, and `test.parquet` (7,046 / 914 / 868 rows). **You can train immediately after installing dependencies; training does not download the source dataset again.** The labels are computed from `clears / attempts` when the data loader reads these files.

If you want to build a new subset, run this command **before** training:

```powershell
python -m data_processing.build_subset --max-levels 100000 --min-attempts 500
```

This streams and downloads the source dataset from Hugging Face, filters levels with fewer than 500 attempts, samples up to 100,000 qualifying levels, and writes new train/validation/test Parquet files in `data_processing/mm2_subset/`. Plan for roughly **10–15 minutes or more** for the download and subset build, depending on your connection and device. Rebuilding replaces the local split files, so the saved results above may no longer be directly comparable. The exact upstream revision and generation command for the committed Parquet snapshot are unknown; see `data_processing/mm2_subset/snapshot_manifest.json`.

On the first training run, `networks/data_loader.py` parses and encodes each split into `data_processing/mm2_subset/cache/`. This is a separate one-time preprocessing step that may also take a while and use substantial disk space. The padded CNN builds a padded cache; GRU, LSTM, and CNN Pooling share a variable-size cache. Later runs reuse a cache unless its Parquet file or encoding version changes. Encoding skips levels it cannot parse (about 8% of the committed subset), leaving 6,489 train, 833 validation, and 799 test levels.

## Train and evaluate

Run the models individually from the repository root:

```powershell
python -m networks.cnn_padding
python -m networks.gru
python -m networks.lstm --mode train --epochs 25 --batch-size 32 --lr 0.001
python -m networks.cnn_pooling
```

The padded CNN trains at 0.001 for 25 epochs and 0.0001 for 50 epochs. The GRU trains at 0.001 for 100 epochs and 0.0001 for 200 epochs. Both print test R² after each run. CNN Pooling defaults to 25 epochs, learning rate 0.001, and batch size 32; it prints test R², MAE, RMSE, and other metrics. These three models write their new `.pt` checkpoint, `.json` training history, and `.png` plots to the **repository root**, with names such as `LevelCnnPooling_25_0.001.pt`; the pooling run also writes a `_test.json` file and final plot copies. Move outputs to a results folder if you want to keep them with the committed examples.

The LSTM trains and validates without reading the test split. Each new run writes its checkpoint, history, and plots into a unique `docs/lstm/runs/<timestamp>_train/` folder. After training, evaluate its validation-selected checkpoint explicitly:

```powershell
python -m networks.evaluate_lstm --checkpoint "docs/lstm/runs/<timestamp>_train/LevelLSTM_25_0.001.pt"
```

Replace `<timestamp>` with the folder printed by the training command. Evaluation saves `evaluation.json` and predictions in that run folder and refuses to overwrite an existing evaluation. Optional checks: `python -m networks.lstm` runs an LSTM smoke check, and `python -m unittest networks.test_lstm -v` runs its unit tests.

## Project files

- `level.py`: Kaitai Struct parser generated from the level format.
- `data_processing/build_subset.py`: optional dataset streaming, filtering, and Parquet split builder.
- `data_processing/encoding.py`: converts level files to 12-channel tile grids and scalar features.
- `networks/data_loader.py`: builds and reuses encoded caches and supplies model batches.
- `networks/training_utils.py`: shared training loop, evaluation, plots, and result history.
- `networks/cnn_padding.py`, `gru.py`, `lstm.py`, `cnn_pooling.py`: the four networks.
- `networks/evaluate_lstm.py`: separate evaluation of a trained LSTM checkpoint.

GPU training is not bit-for-bit repeatable, so rerun scores can differ slightly from the table.
