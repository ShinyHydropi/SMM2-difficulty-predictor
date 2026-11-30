# LSTM sharing package

This folder contains Ishmum's LSTM code, trained weights, final results, and report assets. It works with the existing SMM2 team repository and its shared data pipeline. Personal implementation notes, plans, and presentation rehearsal material are excluded. The original working files remain outside this folder.

- `networks/`: model, data readiness check, evaluator, and tests.
- `requirements-lstm.txt`: the validated LSTM dependencies.
- `docs/lstm/`: editable architecture diagram, exported figures, architecture explanation, and results summary.
- `docs/lstm/final_run/`: selected trained checkpoint, 25-epoch history, run settings, final evaluation, and saved predictions/targets.
- `docs/report/`: local report draft sources and the two LSTM figures. Other members' figures and final results still need integration.

The final-run files came from `docs/lstm/runs/20261130T181706896187Z_train/`. The checkpoint filename records the 25-epoch budget; its weights are from selected epoch 9. Test R-squared is 0.435097 on 799 retained levels. See [the results summary](docs/lstm/lstm_results.md) for all metrics and limitations.

## Setup in the team repository

Run every command below from the team repository root, the directory containing both `networks/` and `results_lstm/`. The package uses the existing `networks/data_loader.py`, `networks/training_utils.py`, `data_processing/encoding.py`, its supporting modules, and `level.py`. Those shared files are already in the team repository and are not duplicated here.

The original experiment used shared code from repository commit `db46092c323ea04e23342be277c7848e0b5109cd`. Its source hashes are recorded in the supplied evaluation JSON, so later pipeline changes can be identified.

Keep the existing `data_processing/mm2_subset/train.parquet`, `val.parquet`, and `test.parquet`. Do not regenerate the subset to reproduce these results. The loader rebuilds encoded caches automatically when needed. The original experiment used cache version 3 and retained 6,489 training, 833 validation, and 799 test levels.

Use Python 3.12. If you need a new environment:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
```

Install dependencies and copy the four LSTM modules into their normal repository locations:

```sh
python -m pip install -r results_lstm/requirements-lstm.txt
cp results_lstm/networks/*.py networks/
```

The copy updates only the four LSTM-owned files. It leaves the shared loader, encoder, training utilities, and other networks alone. Run commands through `python -m networks...`, rather than running files inside this snapshot directly. The model automatically selects CUDA, then Apple MPS, then CPU. Exact numerical reproduction across devices is not guaranteed.

## Check the implementation

```sh
python -m unittest networks.test_lstm -v
python -m networks.check_lstm_data
python -m networks.lstm --mode smoke
```

The unit tests use synthetic inputs. The data check and smoke check use real training/validation data and may build caches. The smoke check runs forward/backward without an optimizer update. None of these commands evaluates the held-out test set.

## Train a new model

```sh
python -u -m networks.lstm --mode train --epochs 25 --batch-size 32 --lr 0.001
```

Each training run prints its new directory under `docs/lstm/runs/`. It uses seed 444 and saves the checkpoint with the lowest shared batch-average validation BCE. Training does not evaluate the test set.

Evaluate that new run by replacing `REPLACE_WITH_NEW_RUN_FOLDER` with the folder printed during training:

```sh
python -m networks.evaluate_lstm --checkpoint "docs/lstm/runs/REPLACE_WITH_NEW_RUN_FOLDER/LevelLSTM_25_0.001.pt"
```

The evaluator writes per-level validation/test metrics, mean-baseline scores, and saved predictions next to the checkpoint. It refuses to overwrite an existing evaluation. Keep the checkpoint's matching history JSON beside it. Test results are for reporting, not choosing another model or training configuration.

## Verify the supplied trained checkpoint without retraining

The saved `evaluation.json` already contains its results. If you need to reproduce the prediction pass, copy only the supplied checkpoint and history into a separate output directory so the original evidence stays intact:

```sh
mkdir -p docs/lstm/runs/recheck_saved_checkpoint
cp results_lstm/docs/lstm/final_run/LevelLSTM_25_0.001.pt docs/lstm/runs/recheck_saved_checkpoint/
cp results_lstm/docs/lstm/final_run/LevelLSTM_25_0.001.json docs/lstm/runs/recheck_saved_checkpoint/
python -m networks.evaluate_lstm --checkpoint docs/lstm/runs/recheck_saved_checkpoint/LevelLSTM_25_0.001.pt
```

Use an unused output directory. If it already contains an evaluation, the command deliberately stops rather than overwriting it. The supplied `evaluation_predictions.npz` also lets you check metric calculations without another model prediction pass.

## Data limitation and report files

The shared parser interprets some clear-condition IDs as signed integers and skips affected rows. This experiment retained 8,121 of 8,828 source rows. If the team repairs the parser or changes the split files, rebuild caches and rerun all compared models consistently. `docs/lstm/final_run/evaluation.json` records the original checkpoint, source, and data hashes for checking provenance.

The report directory is a draft for team integration. It includes only the two LSTM figures and still needs the other members' figures and final results. This package excludes caches, virtual environments, intermediate runs, duplicate run plots, and exported PDF previews.
