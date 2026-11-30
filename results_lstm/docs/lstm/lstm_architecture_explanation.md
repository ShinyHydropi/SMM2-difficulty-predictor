# Implemented LSTM architecture for clear rate prediction

## Report text

The LSTM predicts a Super Mario Maker 2 level's clear rate from its geometry and level settings. Each area is encoded as the team's 12-channel multi-hot tile grid, whose channels mark gameplay roles such as solid ground, hazards, and enemies. The overworld and horizontal subworld have maximum shapes of `12 x 27 x 240`; the vertical subworld has a maximum shape of `12 x 168 x 48`. Actual sequence lengths vary between levels.

Horizontal areas are read one column at a time from left to right, following the usual direction of horizontal progression in Mario. Each step contains `12 x 27 = 324` features, with up to 240 steps. Vertical subworlds are read one row at a time from bottom to top, giving `12 x 48 = 576` features per step and up to 168 steps. This ordering represents spatial progression, not the player's actual route through backtracking or pipes. The LSTM carries a learned summary of earlier slices into later ones.

Each area type has its own single-layer, unidirectional LSTM with 64 hidden units. Packed sequences exclude padded time steps using the actual width or height. The final hidden state gives a 64-value summary of the area. Missing or unused subworld branches contribute exact zero vectors; they are not processed as real sequences.

The summaries are concatenated with 154 scalar inputs: the shared loader's 150 level-setting values plus four actual area sizes in tiles. The size fields also determine sequence lengths. Scalars are used without normalization, matching the shared pipeline. Concatenation gives `64 + 64 + 64 + 154 = 346` values. A fully connected layer maps these to 256 units with ReLU, followed by a `256 -> 1` layer and sigmoid. The model has **453,121 trainable parameters**. No convolution, extra LSTM layers, attention, or dropout was added.

## Training and results

The model was trained from scratch for 25 epochs with Adam, binary cross-entropy, learning rate `1e-3`, batch size 32, and seed 444. Training ran on the Mac's MPS GPU in 16 minutes 41 seconds. Epoch 9 had the lowest shared batch-average validation BCE and was selected before testing. Final reported metrics were computed over individual levels, including partial batches.

The existing saved splits provided 6,489 usable training levels, 833 validation levels, and 799 test levels, from source files filtered to at least 500 attempts. The target is clears divided by attempts; outcome statistics are not model inputs. The baseline predicts the training-set mean clear rate, 0.1136469722, for every level.

| Test metric | LSTM | Training mean baseline |
| --- | ---: | ---: |
| BCE | 0.291214 | 0.350990 |
| MAE | 0.087459 | 0.124929 |
| RMSE | 0.141636 | 0.188451 |
| R-squared | 0.435097 | -0.000063 |

The LSTM reduced test RMSE by 24.84% relative to this baseline. Its average absolute clear-rate error was 8.75 percentage points versus 12.49 for the baseline. These are single-seed results on the retained test subset, not a ranking against the team's other models.

## Limitations

The unchanged shared parser excludes 707 of 8,828 source rows because of a signed/unsigned clear-condition ID mismatch, including 69 test rows. Results therefore describe the retained subset. Later epochs reduced training loss without improving the best validation loss, so final-epoch weights were not used. Checkpoint selection follows the shared helper's unweighted average of batch losses; final reported metrics are averaged per level. Team comparisons require the same retained rows and metric definitions.

## Figure caption

Implemented LSTM architecture for clear-rate prediction. Three independent 64-unit LSTMs read columns of horizontal areas or rows of vertical areas. Their summaries are concatenated with 150 level-setting values and four true area sizes into 346 values, followed by fully connected layers of 256 and one unit and a sigmoid. Packed sequences exclude padded steps; unused subworlds contribute zero summaries. Grid dimensions shown are maxima.

## Parameter count

- Each horizontal LSTM: 99,840 parameters.
- Vertical LSTM: 164,352 parameters.
- First fully connected layer: `346 x 256 + 256 = 88,832` parameters.
- Output layer: `256 + 1 = 257` parameters.
- Total: `99,840 + 99,840 + 164,352 + 88,832 + 257 = 453,121`.

See [experiment results](lstm_results.md) for provenance and [the package README](../../README.md) for setup, training, and evaluation commands.
