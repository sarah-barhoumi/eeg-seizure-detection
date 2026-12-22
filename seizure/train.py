"""Patient-specific seizure detection with cross-validation by recording.

Each fold holds out one recording with a seizure plus a share of the
seizure-free recordings, so a test window never comes from a recording seen
in training (no leakage between overlapping windows).

    python -m seizure.train --patient chb01 --model eegnet
    python -m seizure.train --synthetic --epochs 3     # quick check, no data
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import WIN_S, Dataset, build_dataset
from .metrics import event_metrics, smooth, summarize_events, window_metrics
from .models import MODELS, build_model


def make_folds(ds: Dataset) -> list[list[int]]:
    """One fold per seizure recording; seizure-free recordings spread round-robin."""
    seiz = [i for i, r in enumerate(ds.recordings) if r.has_seizure]
    normal = [i for i, r in enumerate(ds.recordings) if not r.has_seizure]
    if not seiz:
        raise ValueError("need at least one recording with a seizure")
    return [[s] + normal[k::len(seiz)] for k, s in enumerate(seiz)]


def train_model(name, X, y, fs, epochs, lr, batch, neg_ratio, device, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(name, X.shape[1], X.shape[2], fs).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for ep in range(epochs):
        # undersample the (very common) background windows anew each epoch
        idx = np.concatenate([pos, rng.choice(neg, min(len(neg), neg_ratio * len(pos)), replace=False)])
        rng.shuffle(idx)
        n_neg = len(idx) - len(pos)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / max(len(pos), 1), device=device))
        model.train()
        total = 0.0
        for i in range(0, len(idx), batch):
            b = idx[i:i + batch]
            xb = torch.from_numpy(X[b].astype(np.float32)).to(device)
            # light augmentation: random amplitude scaling
            xb = xb * torch.empty(len(b), 1, 1, device=device).uniform_(0.8, 1.2)
            yb = torch.from_numpy(y[b].astype(np.float32)).to(device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        sched.step()
        print(f"    epoch {ep + 1:2d}/{epochs}  loss {total / len(idx):.4f}")
    return model


@torch.no_grad()
def predict(model, X, device, batch=512):
    model.eval()
    out = [torch.sigmoid(model(torch.from_numpy(X[i:i + batch].astype(np.float32)).to(device))).cpu().numpy()
           for i in range(0, len(X), batch)]
    return np.concatenate(out) if out else np.zeros(0)


def plot_results(out: Path, ds: Dataset, pred: dict, smooth_k: int, thr: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    y = np.concatenate([pred[r]["y"] for r in pred])
    p = np.concatenate([pred[r]["p"] for r in pred])
    fpr, tpr, _ = roc_curve(y, p)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot(fpr, tpr, lw=2)
    ax.plot([0, 1], [0, 1], "--", c="gray", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (all test windows)")
    fig.tight_layout()
    fig.savefig(out / "roc.png", dpi=150)
    plt.close(fig)

    # probability over time for each recording containing a seizure
    seiz_recs = [r for r in pred if ds.recordings[r].has_seizure]
    fig, axes = plt.subplots(len(seiz_recs), 1, figsize=(9, 1.6 * len(seiz_recs)), squeeze=False)
    for ax, r in zip(axes[:, 0], seiz_recs):
        t = pred[r]["t"] / 60
        for a, b in ds.recordings[r].seizures:
            ax.axvspan(a / 60, b / 60, color="tab:red", alpha=0.3, lw=0)
        ax.plot(t, smooth(pred[r]["p"], smooth_k), lw=0.8)
        ax.axhline(thr, c="gray", ls="--", lw=0.8)
        ax.set_ylim(0, 1)
        ax.set_ylabel(ds.recordings[r].name.replace(".edf", ""), rotation=0, ha="right", va="center", fontsize=8)
    axes[-1, 0].set_xlabel("time (min)  -  red: annotated seizure, blue: predicted probability")
    fig.tight_layout()
    fig.savefig(out / "timeline.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--patient", default="chb01")
    p.add_argument("--model", choices=list(MODELS), default="eegnet")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--neg-ratio", type=int, default=5, help="background windows per seizure window, per epoch")
    p.add_argument("--smooth", type=int, default=3, help="moving average over k windows before alarms")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--synthetic", action="store_true", help="use fake data (pipeline check)")
    p.add_argument("--out", default="results")
    args = p.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.synthetic:
        from .synthetic import fake_dataset
        ds, tag = fake_dataset(), "synthetic"
    else:
        ds, tag = build_dataset(args.patient), args.patient
    out = Path(args.out) / f"{tag}_{args.model}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{tag}: {len(ds.recordings)} recordings, {len(ds.y)} windows "
          f"({int(ds.y.sum())} seizure), device={device}")

    folds = make_folds(ds)
    pred, events, t0 = {}, [], time.time()
    for k, test_recs in enumerate(folds):
        test = np.isin(ds.rec, test_recs)
        print(f"fold {k + 1}/{len(folds)}: test on {[ds.recordings[r].name for r in test_recs]}")
        model = train_model(args.model, ds.X[~test], ds.y[~test], ds.fs, args.epochs, args.lr,
                            args.batch, args.neg_ratio, device, args.seed + k)
        for r in test_recs:
            m = (ds.rec == r) & ds.uniform
            order = np.argsort(ds.t[m])
            t, y = ds.t[m][order], ds.y[m][order]
            prob = predict(model, ds.X[m][order], device)
            pred[r] = {"t": t, "y": y, "p": prob}
            events.append(event_metrics(t, smooth(prob, args.smooth), ds.recordings[r].seizures,
                                        duration_s=t[-1] + WIN_S, thr=args.threshold, win_s=WIN_S))

    y = np.concatenate([pred[r]["y"] for r in pred])
    prob = np.concatenate([pred[r]["p"] for r in pred])
    results = {
        "patient": tag, "model": args.model,
        "n_params": sum(p.numel() for p in build_model(args.model, ds.X.shape[1], ds.X.shape[2], ds.fs).parameters()),
        "window": window_metrics(y, prob, args.threshold),
        "event": summarize_events(events),
        "config": vars(args), "train_time_s": round(time.time() - t0, 1),
    }
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    np.savez(out / "predictions.npz", **{f"{ds.recordings[r].name}_{k}": v for r in pred for k, v in pred[r].items()})
    plot_results(out, ds, pred, args.smooth, args.threshold)
    w, e = results["window"], results["event"]
    print(f"\nwindow: AUROC {w['auroc']:.3f}  sens {w['sensitivity']:.3f}  spec {w['specificity']:.3f}")
    print(f"event : {e['detected']}/{e['seizures']} seizures  "
          f"{e['false_alarms_per_hour']:.2f} FA/h  median latency {e['median_latency_s']:.0f} s")
    print(f"saved to {out}")
    return results


if __name__ == "__main__":
    main()
