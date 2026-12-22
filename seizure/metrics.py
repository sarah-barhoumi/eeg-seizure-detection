"""Window-level and event-level metrics.

Window-level scores (AUROC, sensitivity, specificity) are standard but say
little about clinical use. Event-level scores answer the real questions:
how many seizures are caught, how late, and how many false alarms per hour.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def smooth(p: np.ndarray, k: int) -> np.ndarray:
    """Causal moving average over the last k windows (usable online)."""
    if k <= 1:
        return p
    c = np.cumsum(np.insert(p, 0, 0.0))
    out = np.empty_like(p)
    for i in range(len(p)):
        lo = max(0, i - k + 1)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def window_metrics(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict:
    pred = p >= thr
    tp = int(np.sum(pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    return {
        "auroc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "n_windows": int(len(y)),
        "n_seizure_windows": int(y.sum()),
    }


def _alarm_events(t: np.ndarray, alarm: np.ndarray, win_s: float):
    """Merge consecutive positive windows into (start, end) alarm events."""
    events, start = [], None
    for i, a in enumerate(alarm):
        if a and start is None:
            start = t[i]
        if start is not None and (not a or i == len(alarm) - 1):
            end = t[i] + win_s if a else t[i - 1] + win_s
            events.append((start, end))
            start = None
    return events


def event_metrics(t: np.ndarray, p_smooth: np.ndarray, seizures, duration_s: float,
                  thr: float = 0.5, win_s: float = 4.0) -> dict:
    """Event metrics for one recording (t sorted, p already smoothed)."""
    alarms = _alarm_events(t, p_smooth >= thr, win_s)
    detected, latencies = 0, []
    for a, b in seizures:
        hits = [s for s, e in alarms if s < b and e > a]
        if hits:
            detected += 1
            # the decision on a window is available at its end
            latencies.append(max(0.0, min(hits) + win_s - a))
    false_alarms = sum(1 for s, e in alarms if not any(s < b and e > a for a, b in seizures))
    return {"n_seizures": len(seizures), "detected": detected, "latencies_s": latencies,
            "false_alarms": false_alarms, "hours": duration_s / 3600}


def summarize_events(per_rec: list[dict]) -> dict:
    n = sum(r["n_seizures"] for r in per_rec)
    det = sum(r["detected"] for r in per_rec)
    hours = sum(r["hours"] for r in per_rec)
    lat = [x for r in per_rec for x in r["latencies_s"]]
    return {
        "seizures": n,
        "detected": det,
        "event_sensitivity": det / n if n else float("nan"),
        "false_alarms_per_hour": sum(r["false_alarms"] for r in per_rec) / hours if hours else float("nan"),
        "median_latency_s": float(np.median(lat)) if lat else float("nan"),
        "hours": hours,
    }
