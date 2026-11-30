# LSTM experiment results

Ishmum's completed baseline experiment, November 30, 2026. The selected LSTM outperformed a constant training-mean predictor on 799 retained test levels. It was selected using validation only; no further tuning followed test evaluation.

## Configuration

| Setting | Value |
| --- | --- |
| Model | Three independent single-layer, unidirectional LSTMs, 64 hidden units each |
| Prediction head | 346 -> 256 with ReLU -> 1 with sigmoid |
| Scalars | 150 settings plus four actual sizes, unnormalized |
| Trainable parameters | 453,121 |
| Optimizer and loss | Adam, binary cross-entropy |
| Learning rate and batch size | 0.001 and 32 |
| Seeds | Python, NumPy, PyTorch: 444; shared bucket sampler: 0 |
| Epoch budget and selected epoch | 25 epochs; selected epoch 9 |
| Selection criterion | Lowest shared batch-average validation BCE |
| Device and environment | Apple M5 Pro, MPS; Python 3.12.14, PyTorch 2.8.0 |
| Training command runtime | 1,001.0 seconds, approximately 16 minutes 41 seconds |
| Peak process resident memory | Approximately 3.26 GiB, not whole-machine memory |
| Pipeline | Existing committed Parquet splits, shared encoder, raw cache version 3 |

## Data and final metrics

| Split | Source levels | Retained levels | Excluded levels |
| --- | ---: | ---: | ---: |
| Train | 7,046 | 6,489 | 557 |
| Validation | 914 | 833 | 81 |
| Test | 868 | 799 | 69 |

The baseline always predicts **0.1136469722**, the mean clear rate of the retained training levels. Every final metric is computed per level. BCE, MAE, and RMSE use clear-rate fractions, not percentages.

| Metric | Validation LSTM | Validation baseline | Test LSTM | Test baseline |
| --- | ---: | ---: | ---: | ---: |
| BCE | 0.330079 | 0.384701 | 0.291214 | 0.350990 |
| MAE | 0.101471 | 0.132960 | 0.087459 | 0.124929 |
| RMSE | 0.169721 | 0.206996 | 0.141636 | 0.188451 |
| R-squared | 0.324219 | -0.005216 | 0.435097 | -0.000063 |

Test RMSE was 24.84% lower than the baseline. MAE corresponds to 8.75 percentage points of average absolute error versus 12.49. R-squared is not classification accuracy.

## Report ready summary

We trained a three-branch LSTM with 453,121 parameters for 25 epochs using Adam and binary cross-entropy. The epoch-9 checkpoint was selected by validation loss before testing. On 799 retained test levels, it achieved MAE 0.0875, RMSE 0.1416, and R-squared 0.4351. A constant predictor using the training-set mean achieved MAE 0.1249, RMSE 0.1885, and R-squared approximately zero. This represents a 24.8% reduction in RMSE for this single-seed experiment. The unchanged shared parser excluded 707 source rows, including 69 test rows, because of a signed/unsigned clear-condition ID mismatch; the results apply to the retained subset.

## Reproduction and saved evidence

Follow [the package README](../../README.md) to install dependencies and place the LSTM modules in the team repository. Then, from the repository root:

```sh
.venv/bin/python -m unittest networks.test_lstm -v
.venv/bin/python -u -m networks.lstm --mode train --epochs 25 --batch-size 32 --lr 0.001
```

The training command starts a new run in a unique folder. The supplied completed run is in [final_run/](final_run/), copied from the original `docs/lstm/runs/20261130T181706896187Z_train/`. Its selected weights are `LevelLSTM_25_0.001.pt`; the filename records the epoch budget, not the selected epoch. Checkpoint SHA-256:

`2c81344e04a13236fefe000c07f8758ce2495e4bb82f18608155cf3e1633553f`

The supplied folder holds history, runtime metadata, `evaluation.json`, and `evaluation_predictions.npz`. The loss figure is [lstm_training_loss.png](lstm_training_loss.png). Evaluation JSON records source/data hashes. Saved predictions allow metrics to be recomputed without another test-set model pass. Intermediate training outputs remain local; these selected final artifacts are included for teammates.

Final evaluation used `python -m networks.evaluate_lstm --checkpoint <selected-checkpoint>`. It refuses to overwrite this run's evaluation. Do not use the observed test scores to choose another model or training run.

## Limitations and team handoff

- One seed and one held-out split; no confidence intervals or significance claims.
- The parser issue excluded about 8% of source rows. No shared code or LSTM-only data repair was made.
- Checkpoint selection used batch-average BCE; final scores use per-level aggregation.
- Later training loss decreased without improving the best validation loss; the last epoch was not selected.
- Other-model rankings require their actual results, identical retained rows, and identical metrics. Their results are not inferred here.

Use [the architecture explanation](lstm_architecture_explanation.md), updated PNG, and its `docs/report/figures/` copy for the report.
