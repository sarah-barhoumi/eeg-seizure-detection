"""Fake EEG with seizure-like bursts, to test the pipeline without data."""
from __future__ import annotations

import numpy as np

from .data import CHANNELS, TARGET_FS, Dataset, from_arrays
from .summary import Recording


def fake_recording(duration_s: float, seizures, fs=TARGET_FS, n_ch=len(CHANNELS), rng=None):
    rng = rng or np.random.default_rng(0)
    n = int(duration_s * fs)
    x = rng.standard_normal((n_ch, n)).astype(np.float32)
    t = np.arange(n) / fs
    for a, b in seizures:
        m = (t >= a) & (t < b)
        # rhythmic 3-5 Hz high-amplitude discharge on a subset of channels
        f = rng.uniform(3, 5)
        x[: n_ch // 2, m] += 4 * np.sin(2 * np.pi * f * t[m])
    return x


def fake_dataset(n_seizure_recs=3, n_normal_recs=3, duration_s=600, seed=0) -> Dataset:
    rng = np.random.default_rng(seed)
    signals, recs = [], []
    for i in range(n_seizure_recs + n_normal_recs):
        seiz = []
        if i < n_seizure_recs:
            a = float(rng.uniform(100, duration_s - 100))
            seiz = [(a, a + float(rng.uniform(30, 60)))]
        signals.append(fake_recording(duration_s, seiz, rng=rng))
        recs.append(Recording(f"fake_{i:02d}.edf", seiz))
    return from_arrays(signals, TARGET_FS, recs)
