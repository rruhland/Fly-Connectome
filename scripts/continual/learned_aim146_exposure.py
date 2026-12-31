"""Use a measured activation timestamp even when it is the first velocity."""
import gzip
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import learned_aim146_desk as bench
from .learned_aim146_lab import actor, ROOT

PLAN = ROOT/"EXPOSURE.md"
EXTRA = {PLAN,Path(__file__)}
HERE = ROOT/"exposure"


def flow(self):
    if not self.missing_turn:
        return actor.reading(self.marks)
    if self.vision.first is None or not self.active_mark:
        return None
    # The existing reader ignores the velocity AT the cue. Only its exposure
    # timestamp starts the window. A placeholder at that instant is never used
    # as a measurement of either the incoming or outgoing ball.
    stamp = self.vision.first[1]
    before = [item for item in self.marks if item[0]<stamp]
    after = [item for item in self.marks if item[0]>stamp]
    if any(x[2] for x in before) or not all(x[2] for x in after):
        raise ValueError("noncausal cue")
    return actor.reading([*before,(stamp,0.,True),*after])


def need(name):
    with gzip.open(ROOT/f"{name}-ordinary.json.gz") as f:
        rooms = json.load(f)["groups"]
    return any(r["eligible"] and r["optical"] is None for rows in rooms.values() for r in rows)


def source(name,key):
    base = ROOT if key=="ordinary" and not need(name) else HERE
    return base/f"{name}-{key}.json.gz"


def main(name):
    HERE.mkdir(exist_ok=True)
    with patch.object(bench,"ROOT",HERE), patch.object(bench.rig.Control,"flow",flow):
        for key in ("higher","tilt","ordinary"):
            if key!="ordinary" or need(name):
                bench.run(name,key,extra=EXTRA)


if __name__ == "__main__":
    for name in sys.argv[1:] or bench.PROFILES:
        main(name)
