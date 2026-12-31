"""CL2024. Seal one acquired direction before reading the remaining opening rosters."""
from pathlib import Path
import json
import sys
import numpy as np

from . import rival_open_live as live, rival_open_fit as fit
from .rival_open_trial import ROOT, base, capture

LOCK = ROOT / "selection.json"


def chosen():
    data = base.read(fit.PRACTICE)
    paths = set(map(Path, data["pins"]))
    assert base.pins(paths) == data["pins"]
    index = fit.select(data["rows"], data["directions"])
    assert data["selected"] == index
    return dict(direction=data["directions"][index]), paths | {fit.PRACTICE}


def freeze():
    from .rally_rebuild_teacher import cpu
    movement, files = chosen()
    with live.WEIGHTS.open("x") as f:
        json.dump(movement, f)
        f.write("\n")
    files.add(Path(__file__))
    np.testing.assert_array_equal(live.load(files), movement["direction"])
    with LOCK.open("x") as f:
        json.dump(dict(pins=base.pins(files), cpu=cpu()), f)
        f.write("\n")


def transfer():
    pins = json.loads(LOCK.read_bytes())["pins"]
    assert pins == base.pins(map(Path, pins))
    capture.capture((930, 914), "held", extra=[LOCK, *map(Path, pins)])


if __name__ == "__main__":
    sys.setrecursionlimit(7800)
    {"freeze": freeze, "transfer": transfer}[sys.argv[1]]()
