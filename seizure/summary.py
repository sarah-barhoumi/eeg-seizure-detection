"""Parse the chbXX-summary.txt files shipped with CHB-MIT.

Each patient folder contains a summary listing every recording and the
start/end (in seconds from the start of the file) of each seizure, e.g.:

    File Name: chb01_03.edf
    Number of Seizures in File: 1
    Seizure Start Time: 2996 seconds
    Seizure End Time: 3036 seconds

Some patients use "Seizure 1 Start Time:" instead, both are handled.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_FILE = re.compile(r"File Name:\s*(\S+\.edf)", re.IGNORECASE)
_START = re.compile(r"Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
_END = re.compile(r"Seizure(?:\s+\d+)?\s+End Time:\s*(\d+(?:\.\d+)?)", re.IGNORECASE)


@dataclass
class Recording:
    name: str
    seizures: list[tuple[float, float]] = field(default_factory=list)

    @property
    def has_seizure(self) -> bool:
        return bool(self.seizures)


def parse_summary(text: str) -> list[Recording]:
    recordings: dict[str, Recording] = {}
    current: Recording | None = None
    start: float | None = None
    for line in text.splitlines():
        line = line.strip()
        if m := _FILE.match(line):
            current = recordings.setdefault(m.group(1), Recording(m.group(1)))
            start = None
        elif current is None:
            continue
        elif m := _START.match(line):
            start = float(m.group(1))
        elif (m := _END.match(line)) and start is not None:
            current.seizures.append((start, float(m.group(1))))
            start = None
    return list(recordings.values())
