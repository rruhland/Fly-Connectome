"""Recreate the portable, read-only monitor using synthetic training weights only."""
import argparse
import json
from pathlib import Path
import zipfile

import numpy as np

from .movement_horizon_trials import ROOT, source


def build(path):
    source.verify()
    models = source.read(source.PREVIOUS)["models"]
    weights = dict(broad=models["broad"], goal=np.mean(models["narrow"], axis=0).tolist())
    entries = {"__main__.py": b"from reader.movement_horizon_reader import main\nmain()\n",
               "reader/__init__.py": b"", "reader/weights.json": json.dumps(
                   weights, separators=(",", ":"), allow_nan=False).encode()}
    for name in ("response_library.py", "movement_horizon_monitor.py", "movement_horizon_reader.py"):
        entries["reader/"+name] = Path(__file__).with_name(name).read_bytes()
    with zipfile.ZipFile(path, "x") as z:
        for key, value in entries.items():
            z.writestr(zipfile.ZipInfo(key), value, compress_type=zipfile.ZIP_DEFLATED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"travel-reader.pyz")
    build(parser.parse_args().output)


if __name__ == "__main__":
    main()
