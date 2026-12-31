"""CL2076. Reissue CL2071 carry and fork only at active high cues."""
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import rival_balance76 as motor, rival_reply45_fork as branch
from . import rival_renew71 as current, rival_arc72_trial as past
from .rival_balance76 import ROOT
from .rival_reversal_encoder import pins

LOCK = ROOT/"PROTOCOL.md"
CHECK = "25362cf5672d877624572670f53625393bc2651724099784d5b431849fa7d1aa"
ROLES = ("stock", "hold", "both")
ORIGINAL = branch.play


def verify():
    assert sha256(LOCK.read_bytes()).hexdigest() == CHECK
    expected = {line[66:]: line[:64] for line in LOCK.read_text().splitlines() if line[64:66] == "  "}
    assert len(expected) == 7 and pins(expected) == expected
    return {LOCK, *map(Path, expected)}


def models(files):
    """Reproduce the acquired tracking parameters, without using evaluation flights."""
    path = past.ROOT/"development.json.gz"
    files.add(path)
    archived = json.loads(gzip.decompress(path.read_bytes()))
    recovered, n = past.movement(files)
    saved = json.loads(motor.WEIGHTS.read_bytes())
    assert n == saved["tracked"] == archived["tracked"]
    assert recovered[2].tolist() == saved["weights"] == archived["weights"]
    return motor.load(files)


def intervention(files, stack):
    """Reinstate all earlier memory streams before stepping from each original cue."""
    old = current.old
    opening = old.opening.load(files)
    balance = models(files)
    jobs = branch.original.job
    base = current.Controller
    prior, _ = old.sample.trained(files)
    create, original_state = jobs.earlier.player, jobs.state
    files.update({*current.update.sources(), current.PLAN, Path(pins.__code__.co_filename),
                  Path(past.match.witness.__file__)})
    files.update(Path(m.__file__) for m in (current, old, old.live, old.retreat, old.sample, old.opening))

    def player(role, experience):
        a = create(role, experience)
        a.flight = old.live.Track(prior, True)
        a.retarget = current.update.Memory()
        return a

    def state(a):
        return dict(original_state(a), transit=a.flight.signature(), ordinary_rising=a.retarget.signature())

    stack.enter_context(patch.object(jobs.earlier, "player", player))
    stack.enter_context(patch.object(jobs, "state", state))
    captured = []

    class Once(motor.extend(base)):
        pending = None

        def __init__(self, ordinary, *library):
            super().__init__(ordinary, *library, opening=opening, balance=balance)

        def cue(self, t, ref, f):
            if self.pending is None:
                base.cue(self, t, ref, f)
                self.high_drive = None
            else:
                self.response = self.pending
                self.pending = None
                super().cue(t, ref, f)
                assert self.high_drive is not None
                captured.append((deepcopy(self.high_drive), self.high_drive))

    def observed(court, capture, cad, saved, base, point, j, change, check):
        assert not captured
        result = ORIGINAL(court, capture, cad, saved, base, point, j, change, check)
        result["cue"] = saved.k
        if change is None:
            assert not captured
            return result
        earlier, live = captured.pop()
        history = point["obs"][saved.k:saved.k+46]
        actions = [earlier.issue(history[k][1] if k < len(history) else None) for k in range(46)]
        n = min(46, live.k)
        np.testing.assert_allclose(np.array(result["action"])[:n, :5], live.tape[:n], atol=1.e-9, rtol=0.)
        shifted = np.flatnonzero(np.any(np.abs(actions[:n]-live.tape[:n]) > 1.e-9, axis=1))
        result["review"] = dict(length=n, at=live.updated, recorded_at=earlier.updated,
                                renewed=live.first[0] if live.first else None,
                                difference=shifted.tolist())
        return result

    stack.enter_context(patch.multiple(branch, Player=Once, play=observed))


class Budget(Exception):
    pass


class Record:
    def __init__(self, start, seconds):
        self.start = self.end = start
        self.seconds = seconds
        self.rows = []
        self.histories = []

    def finished(self, i):
        if i < self.start:
            return True
        if process_time() >= self.seconds-70.:
            raise Budget
        return False

    def __call__(self, i, rows, files):
        assert i == self.end
        original = branch.GAME.read(current.ROOT/f"carry-{i}.json.gz")
        expected = 0
        for p, k, j, m, offset, trial, ticks in past.match.witness.windows(original["game"]):
            if (trial or {}).get("branch") not in motor.arc.prior.HIGH:
                continue
            row = rows[expected]
            assert row["index"] == [i, k, j] and row["branch"] == trial["branch"]
            event = p["placements"]["delivered"][j]
            row["flight"] = past.fingerprint(p, event)
            row["tick"] = m["tick"]
            stock = row["results"]["stock"]
            assert stock["cue"] == m["tick"]-offset
            assert stock["first"]["near_landed"] == event["near_landed"]
            assert bool(stock["first"]["near_contact"]) == bool(event["near_contact"])
            row["n"] = past.match.check_start(p, dict(r=m, j=j), stock["cue"])
            expected += 1
        assert expected == len(rows)
        self.histories.append(dict(i=i, before=original["before"], after=original["after"], n=expected))
        self.rows.extend(rows)
        self.end += 1
        print("game", i, len(rows), round(process_time(), 2), flush=True)


def run(start=0, seconds=585.):
    path = ROOT/f"live-{start}.json.gz"
    assert not path.exists() and 0 <= start < 24
    files = {Path(__file__), *verify(), Path(past.match.__file__)}
    if start:
        earlier = sorted(ROOT.glob("live-*.json.gz"), key=lambda p: int(p.stem.split("-")[1].split(".")[0]))
        prev = json.loads(gzip.decompress(earlier[-1].read_bytes()))
        assert pins(prev["pins"]) == prev["pins"] and prev["end"] == start
        files.add(earlier[-1])
    store = Record(start, seconds)
    try:
        with ExitStack() as stack:
            intervention(files, stack)
            stack.enter_context(patch.object(branch.source, "ARCHIVE", current.ROOT))
            branch.frame("carry", {"stock": None, "hold": "hold", "both": "both"}, store, files)
    except Budget:
        assert store.end > start
    data = dict(start=start, end=store.end, rows=store.rows, histories=store.histories,
                pins=pins(files), cpu=process_time())
    with path.open("xb") as stream:
        stream.write(gzip.compress(json.dumps(data, allow_nan=False, separators=(",", ":")).encode(), mtime=0))
    print("verified", start, store.end, len(store.rows), data["cpu"], flush=True)


if __name__ == "__main__":
    sys.setrecursionlimit(8200)
    run(*([int(sys.argv[1]), float(sys.argv[2])] if len(sys.argv) > 1 else []))
