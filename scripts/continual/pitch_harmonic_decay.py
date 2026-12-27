"""CL1877. One prolonged-delay falsification of the first optical guard."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import pitch_harmonic_damping as late
from .pitch_harmonic_damping import ROOT, digest, films, pair, score, motor


LOCK = "971e0fa52382953632b72393cb4e8a3a5de2ca2c96897de97432a09555314a77"
DEV = ROOT/"decay-development.json.gz"
TEST = ROOT/"decay-replication.json.gz"
GRID = (("join",0.,0.), *((k,3.5,.75) for k in ("observed","ignore","reverse","early")))
original = motor.weight


def weight(kind, threshold, peak, age, clear):
    blend = original(kind, threshold, peak, age, clear)
    if blend == 0.:
        return 0.
    overdue = age-threshold+int(kind=="early")
    return blend+.125*min(1., max(0., overdue-1))


def count_all(y):
    delta = np.diff(y, axis=0)
    def count(x):
        return int(np.count_nonzero(np.diff(np.sign(x[x!=0.]))))
    return [count(axis) for axis in delta.T]


def detail(row, film):
    if row["entry"] is None:
        return
    indices = slice(row["start"]-1,row["stop"]+1)
    for slot in row["slots"]:
        for key in score.ARMS:
            z = np.array([t[key] for t in film["trace"][16:]])
            z[:,1:4] = slot[key] if key=="measured" else np.asarray(slot[key])*score.STEP
            slot["motion"][key]["all_turns"] = count_all(z[indices])
            slot["motion"][key]["travel"] = np.linalg.norm(np.diff(z[indices],axis=0),axis=1).sum()


def main(repeat):
    assert digest(ROOT/"DECAY.md")==LOCK
    base = pair.read(late.DEV)
    assert tuple(base["grid"][base["match"]["observed"]]) == GRID[1]
    files = [Path(__file__), Path(late.__file__), ROOT/"DECAY.md", late.DEV, *map(Path,base["pins"])]
    assert films.src.pins(list(map(Path,base["pins"])))==base["pins"]
    if repeat:
        lock = ROOT/"REPLICATION.md"
        assert digest(DEV) in lock.read_text()
        assert films.src.pins(list(map(Path,pair.read(DEV)["pins"])))==pair.read(DEV)["pins"]
        files += [lock, DEV]
        base = pair.read(late.TEST)
    rows = []
    with patch.multiple(motor, GRID=GRID, weight=weight), late.runtime() as (play,sim):
        for item,previous in zip(score.records(files,repeat),base["rows"],strict=True):
            r = late.episode(*item, play, sim)
            assert r["seed"] == previous["seed"]
            if r["entry"] is not None:
                np.testing.assert_array_equal(r["slots"][0]["issued"],previous["slots"][0]["issued"])
            detail(r, item[2])
            rows.append(r)
        out = late.compare(rows,1)
    for i,stats in enumerate(out["stats"]):
        moved = [r["slots"][i]["motion"] for r in rows if r["entry"] is not None]
        for arm in score.ARMS:
            z = stats["motion"][arm]
            z["all_turns"] = np.sum([a[arm]["all_turns"] for a in moved],axis=0)
            z["travel"] = sum(a[arm]["travel"] for a in moved)
        stats["all_pass"] = stats["passed"] and all(
            stats["motion"][k]["all_turns"].sum() <= out["stats"][0]["motion"][k]["all_turns"].sum()
            for k in score.ARMS)
        print(i,stats["rank"],stats["all_pass"],stats["changes"],stats["motion"],flush=True)
    score.save(TEST if repeat else DEV, dict(**out, rows=rows, grid=GRID, cpu=pair.cpu(),
                                           pins=films.src.pins(files)))


if __name__ == "__main__":
    if sys.argv[1:] not in (["development"], ["replication"]):
        raise SystemExit("Specify development or replication")
    main(sys.argv[1]=="replication")
