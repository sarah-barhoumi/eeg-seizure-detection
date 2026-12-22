"""EEG loading, preprocessing and windowing for CHB-MIT."""
from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from .summary import Recording, parse_summary

# 18 bipolar channels (double banana montage) present in almost every CHB-MIT file.
CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ",
]
TARGET_FS = 128      # Hz, after resampling (CHB-MIT is recorded at 256 Hz)
BAND = (0.5, 40.0)   # Hz, band-pass
WIN_S = 4.0          # window length (s)
STRIDE_S = 4.0       # stride between windows outside seizures (s)
SEIZ_STRIDE_S = 1.0  # denser stride around seizures (s): more positive examples


def pick_channels(names: list[str], wanted=CHANNELS) -> list[int]:
    """Indices of `wanted` in `names`. MNE renames duplicates to e.g. 'T8-P8-0'."""
    upper = [n.upper() for n in names]
    idx = []
    for ch in wanted:
        match = [i for i, n in enumerate(upper) if n == ch or n.startswith(ch + "-")]
        if not match:
            raise ValueError(f"channel {ch} missing")
        idx.append(match[0])
    return idx


def load_edf(path: str | Path) -> tuple[np.ndarray, float]:
    """Return (channels x samples) in microvolts, and the sampling rate."""
    import mne

    raw = mne.io.read_raw_edf(path, preload=False, verbose="error")
    picks = pick_channels(raw.ch_names)
    x = raw.get_data(picks=picks) * 1e6
    return x.astype(np.float32), float(raw.info["sfreq"])


def preprocess(x: np.ndarray, fs: float, target_fs: int = TARGET_FS) -> np.ndarray:
    """Band-pass, resample, then robust per-channel standardisation."""
    sos = butter(4, BAND, btype="bandpass", fs=fs, output="sos")
    x = sosfiltfilt(sos, x, axis=-1)
    if int(fs) != target_fs:
        g = gcd(int(fs), target_fs)
        x = resample_poly(x, target_fs // g, int(fs) // g, axis=-1)
    med = np.median(x, axis=1, keepdims=True)
    q75, q25 = np.percentile(x, [75, 25], axis=1, keepdims=True)
    x = (x - med) / (q75 - q25 + 1e-6)
    return np.clip(x, -20, 20).astype(np.float32)


def make_windows(x: np.ndarray, fs: float, seizures: list[tuple[float, float]],
                 win_s=WIN_S, stride_s=STRIDE_S, seiz_stride_s=SEIZ_STRIDE_S,
                 overlap_thr=0.5):
    """Cut a recording into windows.

    Returns X (n, channels, samples), y (n,), t (start time in s) and
    `uniform` (n,) which marks the windows on the regular grid. Evaluation
    uses only uniform windows, so the extra seizure windows never inflate
    test scores.
    """
    n = x.shape[1]
    w, step = int(win_s * fs), int(stride_s * fs)
    starts = set(range(0, n - w + 1, step))
    for a, b in seizures:
        lo = max(0, int((a - win_s) * fs))
        hi = min(n - w, int(b * fs))
        starts.update(range(lo, hi + 1, int(seiz_stride_s * fs)))
    starts = np.array(sorted(starts), dtype=np.int64)
    t = starts / fs

    overlap = np.zeros(len(starts))
    for a, b in seizures:
        overlap += np.clip(np.minimum(t + win_s, b) - np.maximum(t, a), 0, None)
    y = (overlap / win_s >= overlap_thr).astype(np.int64)

    X = np.stack([x[:, s:s + w] for s in starts]) if len(starts) else np.zeros((0, x.shape[0], w), np.float32)
    return X, y, t, starts % step == 0


@dataclass
class Dataset:
    X: np.ndarray            # (n, channels, samples), float16
    y: np.ndarray            # (n,) 0/1
    t: np.ndarray            # (n,) window start time in its recording (s)
    uniform: np.ndarray      # (n,) bool, on the regular evaluation grid
    rec: np.ndarray          # (n,) index into `recordings`
    recordings: list[Recording]
    fs: int = TARGET_FS

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        seiz = np.array([str(r.seizures) for r in self.recordings])
        np.savez(path, X=self.X, y=self.y, t=self.t, uniform=self.uniform, rec=self.rec,
                 names=np.array([r.name for r in self.recordings]), seizures=seiz, fs=self.fs)

    @classmethod
    def load(cls, path: Path) -> "Dataset":
        import ast
        d = np.load(path)
        recs = [Recording(n, ast.literal_eval(s)) for n, s in zip(d["names"], d["seizures"])]
        return cls(d["X"], d["y"], d["t"], d["uniform"], d["rec"], recs, int(d["fs"]))


def from_arrays(signals: list[np.ndarray], fs: float, recordings: list[Recording]) -> Dataset:
    parts = []
    for i, (x, r) in enumerate(zip(signals, recordings)):
        X, y, t, u = make_windows(x, fs, r.seizures)
        parts.append((X.astype(np.float16), y, t, u, np.full(len(y), i)))
    cols = [np.concatenate(c) for c in zip(*parts)]
    return Dataset(*cols, recordings=list(recordings), fs=int(fs))


def build_dataset(patient: str, raw_dir="data/raw", cache_dir="data/processed") -> Dataset:
    """Preprocess every downloaded recording of a patient (cached as .npz)."""
    cache = Path(cache_dir) / f"{patient}.npz"
    if cache.exists():
        return Dataset.load(cache)
    folder = Path(raw_dir) / patient
    summary = parse_summary((folder / f"{patient}-summary.txt").read_text())
    signals, recs = [], []
    for r in summary:
        path = folder / r.name
        if not path.exists():
            continue
        try:
            x, fs = load_edf(path)
        except ValueError as e:
            print(f"skip {r.name}: {e}")
            continue
        print(f"preprocess {r.name} ({len(r.seizures)} seizure(s))")
        signals.append(preprocess(x, fs))
        recs.append(r)
    if not recs:
        raise FileNotFoundError(f"no EDF file in {folder}, run `python -m seizure.download` first")
    ds = from_arrays(signals, TARGET_FS, recs)
    ds.save(cache)
    return ds
