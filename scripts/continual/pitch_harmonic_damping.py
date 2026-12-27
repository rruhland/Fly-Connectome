"""CL1877. Separate late-flight test on the same archived public films."""
from contextlib import contextmanager
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import pitch_harmonic_score as score, pitch_harmonic_overdue as motor
from .pitch_harmonic_score import ROOT, digest, films, pair, verifier


LOCK = "e6efade18e05b8bcda94f1c4ebe4693572742daaccfdb86112db85fcb8b68efa"
DEV = ROOT/"overdue-development.json.gz"
TEST = ROOT/"overdue-replication.json.gz"


@contextmanager
def runtime():
    base = score.earlier.source()
    token = 'double rate=target[i]-x[10]*correction;'
    assert base.count(token)==1
    cpp = base.replace(token, 'double rate=target[i]+x[10]*(.5*v[i]-target[i]);')
    with TemporaryDirectory() as directory:
        path = Path(directory)/"overdue.cpp"
        path.write_text(cpp)
        with patch.object(pair.run, "CPP", path), pair.runtime() as engines:
            yield engines


def episode(panel, ref, film, e, play, sim):
    w = motor.schedule(e["frames"], e["switch"], e["cycle"])

    def features(x, switch, clock):
        assert np.all(x[:,10::11] == 0) and np.all(x[:,11::11] == 0)
        v = np.repeat(x[None], len(motor.GRID), axis=0)
        v[:,:,10] = w
        return v

    model = SimpleNamespace(features=features, GRID=motor.GRID)
    with patch.object(score,"motor",model):
        row = score.episode(panel,ref,film,e,play,sim)
    if row["entry"] is not None:
        for k,s in enumerate(row["slots"]):
            s["enabled"] = int(sum(w[k]>0))
            a = np.flatnonzero(w[k]>0)
            s["first_enabled"] = None if not len(a) else row["start"]+int(a[0])+1
            if s["first"] is not None:
                assert s["first"] >= s["first_enabled"]
    return row


def compare(rows, fixed=None):
    stats = [score.metrics(rows,k) for k in range(len(motor.GRID))]
    for i,s in enumerate(stats):
        s["checks"] = score.checks(stats[0],s)
        rank = score.ranking(stats,i)
        s["rank"] = rank[:3]+[s["motion"]["pitch"]["mean"]]+rank[3:]
        s["passed"] = not any(rank[:3])
    if fixed is None:
        candidates = [k for k,c in enumerate(motor.GRID) if c[0]=="observed"]
        fixed = min(candidates, key=lambda i:stats[i]["rank"])
    _, delay, gain = motor.GRID[fixed]
    match = {kind: motor.GRID.index((kind,delay,gain)) for kind in ("observed","ignore","reverse","early")}
    return dict(stats=stats, match=dict(join=0, **match))


def main(repeat):
    assert digest(ROOT/"OVERDUE.md")==LOCK
    base = pair.read(score.DEV)
    assert films.src.pins(list(map(Path,base["pins"])))==base["pins"]
    files = [Path(__file__), Path(motor.__file__), Path(score.__file__), score.DEV, ROOT/"OVERDUE.md",
             *map(Path,base["pins"])]
    fixed = None
    if repeat:
        saved = pair.read(DEV)
        fixed = saved["match"]["observed"]
        lock = ROOT/"REPLICATION.md"
        assert digest(DEV) in lock.read_text() and f"overdue index {fixed}" in lock.read_text()
        assert films.src.pins(list(map(Path,saved["pins"])))==saved["pins"]
        files += [lock,DEV]
        base = pair.read(score.TEST)
    rows = []
    with runtime() as (play, sim):
        for item,previous in zip(score.records(files,repeat),base["rows"],strict=True):
            row = episode(*item,play,sim)
            assert previous["seed"] == row["seed"]
            np.testing.assert_array_equal(row["slots"][0]["phases"],previous["slots"][0]["phases"])
            if row["entry"] is not None:
                np.testing.assert_array_equal(row["slots"][0]["issued"],previous["slots"][0]["issued"])
                np.testing.assert_allclose(row["slots"][0]["measured"],previous["slots"][0]["measured"])
            rows.append(row)
            if len(rows)%8==0:
                print(len(rows),pair.cpu(),flush=True)
    out = compare(rows,fixed)
    for k in out["match"].values():
        s = out["stats"][k]
        print(k,motor.GRID[k],s["n"],s["rank"],s["checks"],s["changes"],flush=True)
    pins = films.src.pins(files)
    score.save(TEST if repeat else DEV, dict(**out, rows=rows, pins=pins, grid=motor.GRID, cpu=pair.cpu()))


if __name__=="__main__":
    if sys.argv[1:] not in (["development"],["replication"]):
        raise SystemExit("Specify development or replication")
    main(sys.argv[1]=="replication")
