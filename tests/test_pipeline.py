import numpy as np
import pytest
import torch

from seizure.data import make_windows, pick_channels, preprocess
from seizure.metrics import event_metrics, smooth
from seizure.models import MODELS, build_model
from seizure.summary import parse_summary
from seizure.train import main

SUMMARY = """Data Sampling Rate: 256 Hz
File Name: chb01_01.edf
Number of Seizures in File: 0

File Name: chb01_03.edf
Number of Seizures in File: 1
Seizure Start Time: 2996 seconds
Seizure End Time: 3036 seconds

File Name: chb06_01.edf
Number of Seizures in File: 2
Seizure 1 Start Time: 1724 seconds
Seizure 1 End Time: 1738 seconds
Seizure 2 Start Time: 7461 seconds
Seizure 2 End Time: 7476 seconds
"""


def test_parse_summary():
    recs = parse_summary(SUMMARY)
    assert [r.name for r in recs] == ["chb01_01.edf", "chb01_03.edf", "chb06_01.edf"]
    assert recs[0].seizures == []
    assert recs[1].seizures == [(2996, 3036)]
    assert recs[2].seizures == [(1724, 1738), (7461, 7476)]


def test_pick_channels_handles_mne_duplicates():
    names = ["FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
             "FP2-F4", "F4-C4", "C4-P4", "P4-O2", "FP2-F8", "F8-T8", "T8-P8-0", "P8-O2",
             "FZ-CZ", "CZ-PZ", "P7-T7", "T8-P8-1"]
    assert pick_channels(names)[14] == 14
    with pytest.raises(ValueError):
        pick_channels(names[:5])


def test_preprocess_resamples_and_standardises():
    x = np.random.default_rng(0).standard_normal((18, 256 * 10)).astype(np.float32) * 50
    y = preprocess(x, 256)
    assert y.shape == (18, 128 * 10)
    assert np.abs(np.median(y, axis=1)).max() < 0.1


def test_windows_labels_and_grid():
    fs, dur = 128, 120
    x = np.zeros((2, fs * dur), np.float32)
    X, y, t, uniform = make_windows(x, fs, [(60.0, 80.0)])
    assert X.shape[1:] == (2, 4 * fs)
    # the regular grid covers the recording once, extra windows only near the seizure
    assert uniform.sum() == dur // 4
    assert np.all((t[~uniform] >= 56) & (t[~uniform] <= 80))
    # a window is a seizure window when >= 50 % of it is inside the seizure
    assert y[t == 60].item() == 1 and y[t == 52].item() == 0 and y[t == 58].item() == 1


def test_event_metrics():
    t = np.arange(0, 400, 4.0)
    p = np.zeros_like(t)
    p[(t >= 100) & (t < 120)] = 1   # hits the seizure
    p[(t >= 300) & (t < 308)] = 1   # false alarm
    m = event_metrics(t, p, [(98.0, 130.0)], duration_s=3600)
    assert m["detected"] == 1 and m["false_alarms"] == 1
    assert m["latencies_s"] == [6.0]
    assert np.allclose(smooth(np.array([0, 0, 3.0]), 3), [0, 0, 1])


@pytest.mark.parametrize("name", list(MODELS))
def test_models_output_one_logit_per_window(name):
    m = build_model(name, 18, 512)
    assert m(torch.zeros(5, 18, 512)).shape == (5,)


def test_end_to_end_on_synthetic(tmp_path):
    res = main(["--synthetic", "--epochs", "4", "--out", str(tmp_path)])
    assert res["window"]["auroc"] > 0.9
    assert res["event"]["detected"] == res["event"]["seizures"] == 3
    for f in ["metrics.json", "roc.png", "timeline.png", "predictions.npz"]:
        assert (tmp_path / "synthetic_eegnet" / f).exists()
