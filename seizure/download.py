"""Download a subset of CHB-MIT (PhysioNet, open access) for one patient.

By default: every recording that contains a seizure, plus N seizure-free
recordings. For chb01 with N=7 that is 14 one-hour files (~600 MB).

    python -m seizure.download --patient chb01 --n-normal 7
"""
from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

from .summary import parse_summary

BASE_URL = "https://physionet.org/files/chbmit/1.0.0"


def _fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  ok   {dest.name} (already there)")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  get  {dest.name}")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)


def select_recordings(recordings, n_normal: int):
    seizure = [r for r in recordings if r.has_seizure]
    normal = [r for r in recordings if not r.has_seizure][:n_normal]
    return seizure + normal


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--patient", default="chb01")
    p.add_argument("--n-normal", type=int, default=7, help="number of seizure-free recordings")
    p.add_argument("--out", default="data/raw")
    args = p.parse_args(argv)

    out = Path(args.out) / args.patient
    out.mkdir(parents=True, exist_ok=True)
    summary = out / f"{args.patient}-summary.txt"
    _fetch(f"{BASE_URL}/{args.patient}/{summary.name}", summary)

    recordings = parse_summary(summary.read_text())
    chosen = select_recordings(recordings, args.n_normal)
    n_seiz = sum(len(r.seizures) for r in chosen)
    print(f"{args.patient}: {len(chosen)} recordings, {n_seiz} seizures")
    for r in chosen:
        _fetch(f"{BASE_URL}/{args.patient}/{r.name}", out / r.name)


if __name__ == "__main__":
    main()
