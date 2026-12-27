"""CL1827. Offline two-parameter fit with independently bounded command reissue."""
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from . import cycle_reserve_screen as original, cycle_reserve_play as study
from . import cycle_reserve_audit as check, pitch_slew as motor, motion_quality
from .cycle_reserve_screen import data, prior, historical
from .cycle_reserve_play import old, trial

ROOT = Path("artifacts/cl1827_pitch_slew")
FIT = ROOT/"fit.json"
BASE = ("shared", 0., 0.)
STANDARD = ("ordinary", 0., 0.)
GRID = [BASE, *(("shared", 0., lead) for lead in motor.LEADS if lead),
        *((kind, gain, lead) for kind in ("shared", "axis") for gain in motor.GAINS for lead in motor.LEADS)]


def save(path, files, **content):
    record = dict(**content, cpu=data.cpu(), pins=data.pins(files))
    raw = json.dumps(record, allow_nan=False, default=lambda x:x.tolist()).encode()
    with path.open("xb") as f:
        f.write(gzip.compress(raw, mtime=0) if path.suffix == ".gz" else raw+b"\n")


def inputs():
    return [*study.inputs(), ROOT/"PROTOCOL.md", Path(__file__), Path(motor.__file__),
            *(Path(m.__file__) for m in (original, check, motion_quality, data, data.engine,
                                         prior, historical, motor.motor, motor.motor.rate))]


def source():
    """Use only dormant columns of the CL1608 matrix in this private compilation."""
    cpp = data.engine.run.CPP.read_text()
    a = 'double avg=(u[0]+u[1]+u[2])/3;'
    b = '+a[8]*h+a[9]*v[i]*h/8.+a[10]*u[i]*h/24.;'
    for text in (a, b):
        assert cpp.count(text) == 1
    cpp = cpp.replace(a, a+' A target{},residual{};')
    return cpp.replace(b, '''+a[10]*u[i]*h/24.;
            target[i]=raw+.32*v[i]-.10*u[i];
            if(x[10]>0.){
                target[i]=clamp(target[i],std::max(-8.,v[i]-4.),std::min(8.,v[i]+4.));
                residual[i]=target[i]-2*v[i]+du[i][1]/tick;
            }
        }
        if(x) for(int i=0;i<3;i++){
            double correction=(x[11]!=0. ? (residual[0]+residual[1]+residual[2])/3. : residual[i]);
            double rate=target[i]-x[10]*correction;''').replace(
                'std::floor(raw+.32*v[i]-.10*u[i]+.5)', 'std::floor(rate+.5)')


@contextmanager
def runtime():
    with TemporaryDirectory() as d:
        path = Path(d)/"pitch_slew.cpp"
        path.write_text(source())
        with patch.object(data.engine.run, "CPP", path), data.engine.runtime() as engines:
            yield engines


def metrics(q):
    """Batched CL712 whole-arm RMS and speed-normalized jerk."""
    v = np.diff(q, axis=1)*30
    moving = (abs(v)>3).any(axis=2)
    def rms(x, mask):
        return np.sqrt(((x*x).sum(2)*mask).sum(1)/mask.sum(1).clip(min=1))
    speed = rms(v, moving)
    jerk = rms(np.diff(v, n=2, axis=1)*900, moving[:, :-2]|moving[:, 1:-1]|moving[:, 2:])
    return speed, jerk/np.maximum(speed, 1.e-10), data.fit.turns(q[:, :, 1:4])


def evaluate(e, raw, settings, fitted, play, sim):
    p, = e["p"]
    x, j, _ = motor.inputs(e["x0"], e["frames"], fitted, settings)
    u, q = play(p, e, x, np.repeat(e["state"][None], len(x), axis=0))
    failure = check.audit(e, u, data.common.validate)
    np.testing.assert_array_equal(u[0], e["tape"])
    n, high = data.common.grade(sim, e, u)
    start, stop = e["r"]["start"]-1, min(len(u[0]), e["stop"]+1)
    y = np.repeat(np.asarray([t["measured"] for t in raw["trace"][16:]])[None], len(u), axis=0)
    np.testing.assert_allclose(q[0], y[0,:,1:4], atol=1.e-8, rtol=0.)
    y[:, :, 1:4] = q
    speed, jerk, rapid = metrics(u[:, start:stop]*motor.motor.rate.STEP)
    mspeed, mjerk, mrapid = metrics(y[:, start:stop])
    return dict(seed=raw["seed"], switch=j, length=stop-start-1, hits=n[6], floor=n.min(0), high=high[6],
                speed=speed, jerk=jerk, rapid=rapid, mspeed=mspeed, mjerk=mjerk, mrapid=mrapid,
                failure=failure)


def select(rows):
    def items(k):
        return np.array([r[k] for r in rows])
    lengths = items("length")
    a = {k:items(k).sum(0) for k in ("hits", "floor", "high", "rapid", "mrapid")}
    for k in ("speed", "mspeed", "jerk", "mjerk"):
        a[k] = np.average(items(k), weights=lengths, axis=0)
    n = items("hits")
    lost = (n[:, :1]-n).clip(min=0).sum(0)
    open_loss = ((n[:, :1]>0) & (n==0)).sum(0)
    speed = sum((abs(a[k]/a[k][0]-1)-.05).clip(min=0) for k in ("speed", "mspeed"))
    missing = sum((a[k][0]-a[k]).clip(min=0) for k in ("hits", "floor", "high"))
    penalty = speed*10000 + missing*100 + open_loss*200
    cost = a["jerk"] + a["mjerk"] + 4*(a["rapid"]+a["mrapid"]) + 15*lost
    best = {}
    for kind in ("shared", "axis"):
        ids = [i for i,(method,gain,_) in enumerate(GRID) if method==kind and gain]
        passed = [i for i in ids if penalty[i]==0]
        pick = min(passed or ids, key=lambda i:cost[i]+penalty[i])
        best[kind] = dict(index=pick, passed=len(passed), setting=GRID[pick])
    return dict(best=best, values=a, lost=lost, open_loss=open_loss, penalty=penalty, cost=cost)


def main():
    files = inputs()
    files.extend([study.ROOT/"play.json.gz", study.ROOT/"governed.json.gz"])
    reference, follow = [json.loads(gzip.decompress(path.read_bytes()))["rows"] for path in files[-2:]]
    constants = old.archive.sim.constants()
    fitted = original.weights()
    rows = []
    with runtime() as (play, sim):
        for i, g in enumerate(follow):
            name = "governed" if g["changed"] else "average"
            slot = g.get("slot", reference[i]["slots"]["average"])
            path = study.ROOT/f"{name}-{i}.json.gz"
            files.append(path)
            raw, = old.audit.read(path)
            with study.config("prior"):
                p = old.mechanics(i, raw, constants)
            e = data.engine.example(i, raw, p, "average")
            e.update(x0=data.fit.baseline(e), state=old.audit.initial(raw)["table"])
            row = evaluate(e, raw, GRID, fitted, play, sim)
            for k in ("hits", "high", "floor"):
                assert row[k][0] == slot[k]
            rows.append(row)
            print(i, data.cpu(), flush=True)
    choice=select(rows)
    print(choice["best"])
    for i in [0, *(v["index"] for v in choice["best"].values())]:
        print(GRID[i], [round(float(v[i]), 2) for v in choice["values"].values()])
    save(FIT, files, grid=GRID, rows=rows, **choice)


if __name__ == "__main__":
    main()
