"""CL1812. Localize extra turns with continuous timing and outcome windows."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
import time

import numpy as np

from .bounce_discovery import STEP, clock

ROOT = Path("artifacts/cl1812_bounce_discovery")


def events(values):
    """Second turn of each rapid pair, on the read reporting it."""
    for axis, q in enumerate(np.asarray(values).T):
        last = 0
        previous_turn = None
        for t, dv in enumerate(np.diff(q), 1):
            if abs(dv) * 30 <= 3:
                continue
            if dv * last < 0:
                if previous_turn is not None and t-previous_turn <= 3:
                    yield t, axis
                previous_turn = t
            last = dv


def bucket(slot, j):
    """Grade only. Current timestamp is the last read of this turn."""
    now = (j+1) / 30
    n = slot["hits"]
    if n and now < slot["contacts"][n][3]:
        return 0
    next_move = slot["contacts"][n+1] if n+1 < len(slot["contacts"]) else None
    if next_move is not None and 0 < next_move[3] <= now:
        return 2
    return 1


def moments(rows, role, channel, live=False):
    """Separate rapid turns preceding a later power, last chance and after a failed contact."""
    where = np.zeros((3, 3), int)
    axes = np.zeros(3, int)
    intervals = np.zeros(3, int)
    for r in rows:
        slot = r["slots"][role]
        s = slot if live else r
        if s["onset"] is None:
            continue
        q = (np.asarray(slot["issued"])[:, 1:4] * STEP if channel == "issued" else np.asarray(slot["measured"]))
        begin = s["onset"]-1
        end = min(len(q), s["stop"]+1)
        periods = np.zeros(len(q))
        if s["switch"] is not None:
            first = s["onset"]+s["switch"]
            periods[first:s["stop"]] = np.asarray(s["clock"])[:, 1]
            periods[s["stop"]:] = periods[s["stop"]-1]
        # Fixed films give the same bands. Responsive cameras can diverge.
        bands = np.where(periods == 0, 0, np.where(periods >= 8, 1, 2))
        intervals += np.bincount(bands[begin+1:end], minlength=3)
        turns = list(events(q[begin:end]))
        assert len(turns) == slot["motion"][channel]["pitch"]
        for j, axis in turns:
            at = j+begin
            where[bands[at], bucket(slot, at)] += 1
            axes[axis] += 1
    return dict(axes=axes, counts=where, intervals=intervals)


def main():
    refs = [ROOT / "results.json.gz", ROOT / "play.json.gz"]
    out = {}
    for path, label, live in zip(tuple(refs), ("films", "responsive"), (False, True), strict=True):
        rows = [r for r in json.loads(gzip.decompress(path.read_bytes()))["rows"] if r["level"]]
        if live:
            names = dict(ordinary="prior", individual="active", average="average", individual_fixed="frozen")
            for i, row in enumerate(rows):
                for key, slot in row["slots"].items():
                    path = ROOT / f"{names[key]}-{i}.json.gz"
                    refs.append(path)
                    run, = json.loads(gzip.decompress(path.read_bytes()))
                    assert run["seed"] == row["seed"]
                    t = run["trace"][16:]
                    if slot["onset"] is not None:
                        switch, c = clock(t[slot["onset"]:slot["stop"]])
                        assert switch == slot["switch"]
                        slot["clock"] = c
        roles = ("ordinary", "individual", "average", "individual_fixed") if live else (
            "ordinary", "individual", "average", "clock", "phase")
        out[label] = {name: {c: moments(rows, name, c, live) for c in ("issued", "measured")} for name in roles}
    out.update(pins={str(p): sha256(p.read_bytes()).hexdigest() for p in
                     [*refs, Path(__file__).relative_to(Path.cwd()), Path("scripts/continual/bounce_discovery.py")]},
               cpu=time.process_time())
    with (ROOT/"turns.json").open("x") as f:
        json.dump(out, f, indent=2, default=lambda v: v.tolist())
        f.write("\n")


if __name__ == "__main__":
    main()
