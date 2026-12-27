"""CL1906. Grade paired options independently of simulator setup."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from .travel_share import ROLES
from .travel_share_replay import ROOT, RESULT, MODES
from .shared_reversal_score import motion

LEVELS = ("grades", "turns", "measured", "tail", "issued")
SUMMARY = ROOT/"summary.json"


def feasible(ref, trial):
    def acceptable(channel):
        a, b = (v["motion"][channel]["axes"]["arm"] for v in (ref, trial))
        return (.95*a["speed"] <= b["speed"] <= 1.05*a["speed"]
                and b["jerk_per_speed"] <= a["jerk_per_speed"])
    flags = [
        np.all(np.asarray(trial["grades"]) >= np.asarray(ref["grades"])),
        all(trial["motion"][s]["rapid"] <= ref["motion"][s]["rapid"] for s in ("issued", "measured")),
        acceptable("measured"),
        trial["complete"] <= ref["complete"]+1.e-10,
        acceptable("issued"),
    ]
    return np.logical_and.accumulate(flags)


def grades(rows, mode, role):
    records = [r[mode][role] for r in rows]
    scores = np.asarray([x["grades"] for x in records])
    n = scores[:,0,6]
    baseline = np.asarray([r[mode]["base"]["grades"][0][6] for r in rows])
    d = n-baseline
    setup = d.reshape(4, -1).sum(axis=1)
    marks = np.arange(1, 9)
    reach = n[:,None] >= marks
    before = baseline[:,None] >= marks
    tail = [v["complete"] for v in records]
    movements = [v["motion"] for v in records]
    return dict(n=n.sum(), high=scores[:,1,6].sum(), floors=scores.min(axis=2).sum(axis=0),
                reach=reach.sum(axis=0), median=np.median(n), gain=(reach & ~before).sum(axis=0),
                loss=(before & ~reach).sum(axis=0), by_setup=setup, omit=d.sum()-setup.max(),
                by_law=n.reshape(-1, 2).sum(axis=0), by_slot=n.reshape(4, 6, 2).sum(axis=(0, 2)),
                changed=sum(v["first"] is not None for v in records), mean_tail=np.mean(tail), peak_tail=max(tail),
                issued=motion(movements, "issued"), measured=motion(movements, "measured"))


def best(scores, eligible):
    """Choose a common index only from the intersection of the two eligible sets."""
    scores, eligible = np.asarray(scores), np.asarray(eligible, bool)
    if (scores.ndim != 3 or scores.shape != eligible.shape or scores.shape[1] != 2
            or not eligible[:,:,0].all()):
        raise ValueError("Expected two laws per offer with a feasible original option")
    separate = np.where(eligible, scores, -1).max(axis=2)
    shared = np.where(eligible.all(axis=1), scores.sum(axis=1), -1).max(axis=1)
    return dict(shared=shared.sum(), separate=separate.sum(),
                improvements=separate-scores[:,:,0], paired_improvements=shared-scores[:,:,0].sum(axis=1))


def audit(rows, mode):
    assert len(rows) == 48
    assert all((r["i"], r["law"]) == (j//2, ("constant", "speed")[j%2]) for j, r in enumerate(rows))
    trials = [r[mode] for r in rows]
    ok = np.array([[feasible(t["base"], t[k]) for k in ROLES] for t in trials])
    scores = np.array([[t[k]["grades"][0][6] for k in ROLES] for t in trials]).reshape(24, 2, -1)
    options = {}
    for kind in ("share", "limit", "assist", "all_three", "all"):
        mask = [k == "base" or kind == "all" or (kind == "all_three" and k.endswith("SEW"))
                or (k.startswith(kind+"_") and not k.endswith("SEW")) for k in ROLES]
        options[kind] = {level:best(scores[:,:,mask], ok[:,mask,j].reshape(24, 2, -1))
                         for j, level in enumerate(LEVELS)}
    return dict(options=options, rules={k:grades(rows, mode, k) for k in ROLES})


def main():
    data = json.loads(gzip.decompress(RESULT.read_bytes()))
    assert all(sha256(Path(p).read_bytes()).hexdigest() == x for p, x in data["pins"].items())
    output = {mode:audit(data["rows"], mode) for mode in MODES}
    text = json.dumps(output, default=lambda v:v.tolist(), allow_nan=False, indent=2)+"\n"
    if SUMMARY.exists():
        assert SUMMARY.read_text() == text
    else:
        with SUMMARY.open("x") as f:
            f.write(text)
    for mode in MODES:
        for k, v in output[mode]["options"].items():
            print(mode, k, [(int(t["shared"]), int(t["separate"])) for t in v.values()])
    print("CPU", process_time())


if __name__ == "__main__":
    main()
