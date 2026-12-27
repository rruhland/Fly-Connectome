"""CL1871. Robust mechanical grades. The inherited images remain fixed after divergence."""
from pathlib import Path
import numpy as np

from . import rebound_drive_fit as fit
from .rebound_drive_fit import motor, pair, replay, films, ROOT, sessions

ROLES = ("landing","alternate","common","removed","first","ready")
RESULT = ROOT/"results.json.gz"


def summary(rows,role):
    chosen = [r[role] for r in rows]
    n = np.array([x["n"] for x in chosen])
    d = n-np.array([r["landing"]["n"] for r in rows])
    tail = [x["matched"]["tail"] for x in chosen if x["matched"] and x["matched"]["tail_frames"]==15]
    return dict(**{k:sum(x[k] for x in chosen) for k in ("n","high","floor","strong","rises")},
                n_by_slot=n.reshape(-1,4).sum(0),reach=(n[:,None]>=np.arange(1,9)).sum(0),
                median=np.median(n),gains=d.clip(min=0).sum(),losses=-d.clip(max=0).sum(),
                opening=sum((n==0)&(d<0)),omit=d.sum()-d.reshape(-1,4).sum(1).max(),
                groups=d.reshape(-1,4).sum(1),matched=replay.verifier.continuity(chosen,"matched"),
                tail=[len(tail),np.mean(tail) if tail else None])


def variants(e,models):
    x,j = e["x"],e["j"]
    out = [x]
    for k in ROLES[1:]:
        name = k if k in ("removed","common") else "alternate"
        w = np.array(models["common" if k=="common" else "alternate"]["w"])
        clk = motor.clock(e["frames"],True)[1] if k=="first" else e["clock"]
        out.append(motor.control(x,j,motor.basis(clk,name),w[None])[0])
    return np.stack(out)


def evaluate(e,r,models,play,sim):
    x = variants(e,models)
    p, = e["p"]
    u,q = [],[]
    for a,mode in ((x[:-1],"carry"),(x[-1:],"fixed")):
        m = np.repeat(e["state"][None],len(a),axis=0)
        tape,sensor = play(p,e,a,m,learning=mode)
        if mode=="fixed":
            np.testing.assert_array_equal(m[0],e["state"])
        u.append(tape)
        q.append(sensor)
    u,q = np.vstack(u),np.vstack(q)
    np.testing.assert_array_equal(u[0],e["tape"])
    pair.common.validate(e,u)
    start = e["r"]["start"]
    first = len(u[0]) if e["j"] is None else (start+e["j"])
    assert (u[:-1,:first]==u[0,:first]).all()
    n,h = pair.common.grade(sim,e,u)
    for arr,key in ((n,"phases"),(h,"high")):
        np.testing.assert_array_equal(arr[:,0],e["rules"][key])
    nominal = sim(p,u,e["setup"])
    rises = fit.prize.data.motor.heights(nominal,e["deadline"])
    info = e["rules"]
    out = dict(panel=info["name"],i=info["i"],seed=r["seed"],revision=e["j"])
    for i,k in enumerate(ROLES):
        diff = np.flatnonzero((u[i]!=u[0]).any(1))
        out[k] = dict(n=n[6,i],high=h[6,i],floor=n[:,i].min(),strong=h[:,i].min(),rises=rises[i],
                      first=int(diff[0]) if len(diff) else None,diff=int((u[i]!=u[1]).any(1).sum()),
                      phases=n[:,i],high_phases=h[:,i],
                      matched=replay.verifier.quality.movement(u[i],q[i],start,e["stop"],r))
    return out


def main():
    files = [*fit.inputs(),fit.FIT,Path(__file__),replay.RESULT,Path(replay.verifier.__file__),
             Path(replay.verifier.quality.__file__)]
    saved = pair.read(fit.FIT)
    assert films.src.pins(fit.inputs())==saved["pins"]
    assert len(pair.read(fit.CACHE)["bank"])==96
    evidence = pair.read(replay.RESULT)["rows"]
    for d,t in zip(pair.read(fit.CACHE)["bank"],evidence,strict=True):
        assert d["seed"]==t["seed"] and d["phases"]==t["landing"]["phases"]
        assert d["high"]==t["landing"]["high_phases"]
    with pair.runtime() as (play,sim):
        rows = [evaluate(e,r,saved["models"],play,sim) for e,r in fit.batch(test=True)]
    assert len(rows)==48
    reports = {panel:{k:summary([r for r in rows if panel in (r["panel"],"both")],k)
                      for k in ROLES} for panel in ("varied","change","both")}
    sessions.base.write(RESULT,dict(rows=rows,stats=reports,cpu=pair.cpu(),pins=films.src.pins(files)))


if __name__=="__main__":
    main()
