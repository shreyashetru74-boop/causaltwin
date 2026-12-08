"""Download the public benchmark datasets (both hosted on GitHub).

    python -m causaltwin.benchmarks.fetch

* Tennessee Eastman Process (Braatz et al., UIUC) - the standard chemical
  plant fault benchmark: 52 variables, 21 documented faults.
  https://github.com/camaramm/tennessee-eastman-profBraatz
* SKAB - Skoltech Anomaly Benchmark: REAL sensor data from a physical
  water-circulation pump testbed with physically induced faults.
  https://github.com/waico/SKAB  (GPL-3.0)
"""
from __future__ import annotations

import os
import urllib.request

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")
TEP_URL = "https://raw.githubusercontent.com/camaramm/tennessee-eastman-profBraatz/master/{}"
SKAB_URL = "https://raw.githubusercontent.com/waico/SKAB/master/data/{}"

TEP_FILES = ["d00.dat", "d00_te.dat"] + [f"d{i:02d}_te.dat" for i in range(1, 22)]
SKAB_FILES = (["anomaly-free/anomaly-free.csv"] + [f"valve1/{i}.csv" for i in range(16)]
              + [f"valve2/{i}.csv" for i in range(4)] + [f"other/{i}.csv" for i in range(1, 15)])


def _get(url: str, dest: str):
    if os.path.exists(dest):
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    urllib.request.urlretrieve(url, dest)


def fetch(verbose: bool = True):
    for f in TEP_FILES:
        _get(TEP_URL.format(f), os.path.join(ROOT, "tep", f))
    for f in SKAB_FILES:
        _get(SKAB_URL.format(f), os.path.join(ROOT, "skab", f))
    if verbose:
        print(f"datasets ready in {ROOT}")


if __name__ == "__main__":
    fetch()
