# Epileptic seizure detection on EEG (CHB-MIT)

Automatic, patient-specific detection of epileptic seizures on scalp EEG, comparing two deep learning models: **EEGNet** and a **CNN-LSTM**. The data comes from the public [CHB-MIT](https://physionet.org/content/chbmit/1.0.0/) dataset (PhysioNet).

## Problem

A long-term EEG recording spans many hours but contains only a few minutes of seizure, and reviewing it by hand is slow. The goal is to flag seizures automatically while keeping false alarms low. Seizures make up less than 1% of the evaluated windows, so the dataset is highly imbalanced.

## Method

| Step | Choice |
|---|---|
| Signal | 18 bipolar channels (double banana montage), resampled from 256 Hz to 128 Hz |
| Preprocessing | 0.5–40 Hz band-pass filter (4th-order Butterworth, zero phase), robust per-channel normalisation (median / interquartile range) |
| Windows | 4 s long. 4 s stride outside seizures, 1 s stride around them to get more positive examples. A window is labelled "seizure" if at least 50% of it falls inside an annotated seizure |
| Models | EEGNet (Lawhern et al., 2018), about 1.6k parameters. CNN-LSTM (1D convolutions followed by a bidirectional LSTM), about 85k parameters |
| Class imbalance | Background windows undersampled at each epoch (5 to 1), plus `pos_weight` in the BCE loss |
| Post-processing | Causal moving average over 3 windows, then a 0.5 threshold. Consecutive positive windows are merged into a single alarm |
| Validation | One fold per recording containing a seizure: test on that recording and a share of the seizure-free ones, train on all the others. No test window comes from a recording seen in training |

Metrics are computed at two levels:
- **Per window**: AUROC, sensitivity, specificity, F1. Only windows on the regular grid are scored, so the extra windows around seizures do not inflate the results.
- **Per event**: number of seizures detected, false alarms per hour and detection latency. These are the figures that matter most in clinical use.

## Results

Patient chb01: 14 recordings (13.6 h in total), 7 seizures, 7-fold cross-validation, 15 epochs, trained on CPU.

| Model | Parameters | AUROC | Sensitivity (windows) | Specificity (windows) | Seizures detected | False alarms / h | Median latency | Run time (7 folds) |
|---|---|---|---|---|---|---|---|---|
| EEGNet | 1.6k | 0.997 | 96.4% | 99.2% | **7 / 7** | 0.51 | 8 s | 4.7 min |
| CNN-LSTM | 85k | **0.999** | 96.4% | **99.8%** | **7 / 7** | **0.07** | 8 s | 2.0 min |

Both models detect every seizure, with a median latency of 8 s. The difference lies in the false alarms: the CNN-LSTM raises only one in 13.6 h, against 7 for EEGNet. EEGNet is about 50 times smaller, which matters for embedded systems. These figures come from a single patient and a single random seed: they show that the method works, but not which model is better in general.

![Seizure probability over time](results/chb01_cnnlstm/timeline.png)

*CNN-LSTM. Red: annotated seizure. Blue: probability predicted by the model on recordings never seen in training.*

## Running the code

```bash
pip install -r requirements.txt

# 1. Download one patient: all recordings with a seizure + 7 without (~550 MB for chb01)
python -m seizure.download --patient chb01 --n-normal 7

# 2. Train and evaluate (preprocessed data is cached in data/processed/)
python -m seizure.train --patient chb01 --model eegnet
python -m seizure.train --patient chb01 --model cnnlstm

# Check the installation without downloading any data
python -m seizure.train --synthetic --epochs 3
python -m pytest -q
```

A GPU is used automatically when available. Results are saved in `results/<patient>_<model>/`: `metrics.json`, `roc.png`, `timeline.png`.

## Structure

```
seizure/
  summary.py    parses the chbXX-summary.txt annotations
  download.py   downloads recordings from PhysioNet
  data.py       EDF loading, filtering, windowing, cache
  models.py     EEGNet and CNN-LSTM (PyTorch)
  metrics.py    per-window and per-event metrics
  train.py      cross-validation by recording, figures
  synthetic.py  synthetic EEG for the tests
tests/          unit tests and an end-to-end test
```

## Limitations

- The models are patient-specific. Generalising to unseen patients is a much harder problem.
- By default, only some of the seizure-free recordings are used (`--n-normal`). A false alarm rate measured over full days of EEG would be more representative.
- The threshold (0.5) and the moving average length were not tuned. Setting them on a separate validation set could improve the trade-off between sensitivity and false alarms.

## References

- A. Shoeb, *Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment*, PhD thesis, MIT, 2009.
- A. Goldberger et al., *PhysioBank, PhysioToolkit, and PhysioNet*, Circulation, 2000.
- V. Lawhern et al., *EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces*, J. Neural Eng., 2018.
