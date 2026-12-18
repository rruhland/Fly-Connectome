"""CL450. Delay extension until the departing ball travels deep on the far side."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import branch_posture as teacher

ROOT = Path("artifacts/cl450_deep_trigger")
VOTES = Path("artifacts/cl447_public_posture/results.json")
ROLES = ("fold", "late", "public", "idle")
original_case = teacher.case
original_action = teacher.action
original_posture = teacher.posture


def trigger(seq):
    return next(((i, x[0]) for i, x in enumerate(seq)
                 if x is not None and x[1] >= 1.10 and x[4] > .85), None)


def ordinary(bits):
    return [bits[0], False, bits[2]]


def late_bits(x):
    return [bool(x < 0.), True, False]


def choices(role, coarse, vote, common, signal):
    """Separate the post-trigger teacher information from the public policy."""
    start = common if role == "idle" else original_posture(ordinary(vote), "three", common)
    if signal is None or role == "fold":
        return start, start
    bits = late_bits(signal[1]) if role == "public" else coarse
    return start, original_posture(bits, "three", common)


def prepare(files, study):
    votes = study.paths.load(files, VOTES)["rows"]
    points = {}
    for i, role in enumerate(("center", "frozen")):
        path = study.old.audit.job.game.ROOT/role/f"live-{i}.json.gz"
        for game in study.paths.load(files, path)["games"]:
            p, = game["points"]
            points[role, p["card"]["id"]] = p
    rows = {}
    for r in votes:
        key = tuple(r["key"])
        p = points[key[:2]]
        receipt = r["receipt"]
        trace = r["roles"]["fixed"]
        first = receipt+len(trace)
        assert p["obs"][receipt][0] and p["obs"][first][1][4] < -.85
        assert trace and all(v == trace[0] for v in trace)
        signal = trigger([x[1] for x in p["obs"][receipt:first]])
        rows[key] = dict(key=key, vote=trace[0], receipt=receipt, first=first, signal=signal,
                         low=r["low"], labels=r["labels"])
    assert len(rows) == 76
    return rows


def run(slot):
    sys.setrecursionlimit(6000)
    from . import shared_preparation as study
    files = {Path(__file__), Path(teacher.__file__), VOTES}
    data = prepare(files, study)
    write = study._write

    def save(path, out):
        out["pins"].update({str(f.resolve().relative_to(Path.cwd())): study.digest(f) for f in files})
        write(path, out)

    def case(a, guard, w, limits, old, checkpoint, r, p, start, archived):
        info = data[r["player"], r["launch"], r["leg"]]
        receipt, first, signal = info["receipt"], info["first"], info["signal"]
        assert r["first"] == first and p["obs"][receipt][0]
        assert info["low"] != r["legal"]
        assert signal == trigger([x[1] for x in p["obs"][receipt:first]])
        # Without a trigger the first three policies are exactly the same.
        roles = ROLES if signal else ("fold", "idle")

        def posture(bits, role, common):
            assert bits == info["labels"]
            return choices(role, bits, info["vote"], common, signal)

        def action(t, paid, incoming, common, targets, path, at, ref, bounds):
            assert (paid, incoming) == (receipt, first)
            target = targets[int(signal is not None and t >= paid+signal[0])]
            return original_action(t, paid, incoming, common, target, path, at, ref, bounds)

        # Keep the original three-bit implementation available to choices().
        with (patch.object(teacher, "ROLES", roles), patch.object(teacher, "posture", posture),
              patch.object(teacher, "action", action)):
            result = original_case(a, guard, w, limits, old, checkpoint, r, p, start, archived)
        if signal is None:
            for k in ("public", "late"):
                result["trials"][k] = result["trials"]["fold"]
            assert result["trials"]["idle"]["nominal"]["actions"] == archived["actions"]
        contact = old.event(p["events"], "contact", -1, r["leg"])["time"]*60
        result.update(info, rival=contact)
        return result

    with (patch.object(teacher, "ROOT", ROOT), patch.object(teacher, "case", case),
          patch.object(study, "_write", save)):
        teacher.run(slot)


if __name__ == "__main__":
    run(int(sys.argv[1]))
