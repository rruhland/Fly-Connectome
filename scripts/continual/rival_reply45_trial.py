"""CL2045. Collect responsive exercise pairs by original game, with resumable proofs."""
from pathlib import Path
from time import process_time
import gzip
import json
import sys

import numpy as np

from . import rival_reply45_fork as branch
from .rival_reply45_bank import ROOT, BANK, RULES, PLAN, motion, pins, checked, save

DEVELOPMENT = ROOT/"development.json"
LOCK = ROOT/"transfer_lock.json"


def output(panel, i):
    return ROOT/f"{panel}-{i}.json.gz"


def schedule(panel, files):
    model = checked(BANK, files)
    if panel == "earlier":
        names = list(model["actions"])
    elif panel == "next":
        agreement = checked(LOCK, files)
        names = agreement["actions"]
    else:
        raise ValueError(panel)
    return {k: (None if k == "stock" else np.array(model["actions"][k]["direction"])) for k in names}


class Store:
    def __init__(self, panel, actions):
        self.panel, self.actions = panel, list(actions)
        self.latest = 0.

    def finished(self, i):
        path = output(self.panel, i)
        if not path.exists():
            return False
        row = checked(path, set())
        assert row["panel"] == self.panel and row["game"] == i and self.actions == row["actions"]
        return True

    def __call__(self, i, rows, files):
        path = output(self.panel, i)
        assert not path.exists()
        proof = dict(panel=self.panel, game=i, actions=self.actions, rows=rows, pins=pins(files))
        now = process_time()
        proof["cpu"] = now-self.latest
        self.latest = now
        raw = json.dumps(proof, allow_nan=False, separators=(",", ":")).encode()
        tmp = path.with_suffix(".partial")
        tmp.write_bytes(gzip.compress(raw, compresslevel=4, mtime=0))
        tmp.replace(path)
        print("record", i, len(rows), round(now, 1), flush=True)


def run(panel):
    sys.setrecursionlimit(7800)
    files = {Path(__file__), Path(branch.__file__), Path(motion.__file__), RULES, PLAN}
    actions = schedule(panel, files)
    branch.frame(panel, actions, Store(panel, actions), files)


if __name__ == "__main__":
    run(sys.argv[1])
