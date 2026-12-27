"""CL1875. Evaluate how much active motion follows an uninterrupted soft rise."""
from pathlib import Path
import numpy as np

from . import entry_repeat_score as fresh, rebound_drive_setup as bank
from .entry_repeat import pair, motor, old, sessions, films
from .cycle_entry_score import RESULT as PREVIOUS

ROOT = Path("artifacts/cl1875_flight_support")
RESULT = ROOT/"results.json.gz"


def tally(tape,deadline):
    h = np.asarray(tape)[...,1:,:]
    live = np.cumprod((h[...,3]>0)&(h[...,3]<deadline)&(h[...,1]>=.045),axis=-1)
    powered = live*(h[...,0]>.05)
    prefix = np.cumprod(powered,axis=-1)
    later = powered-prefix
    past = np.arange(h.shape[-2])>=live[-1].sum(-1)[...,None]
    return dict(primary=prefix.sum(-1),rises=live.sum(-1),all=powered.sum(-1),
                hard=(live*(h[...,0]>.10)).sum(-1),extra=later.sum(-1),
                beyond=(later*past).sum(-1),hard_extra=(later*past*(h[...,0]>.10)).sum(-1))


def records(files):
    cache = pair.read(bank.CACHE)
    old_rows = pair.read(PREVIOUS)
    roster = pair.read(fresh.RESULT)
    for record in (cache,old_rows,roster):
        assert films.src.pins(list(map(Path,record["pins"])))==record["pins"]
    for x,r in zip(cache["bank"],old_rows["rows"],strict=True):
        assert x["seed"]==r["seed"]
        name,i = x["name"],x["i"]
        a = motor.donor(name,i)
        b = motor.folder(name,i)/f"active-{i%24}.json.gz"
        files.extend([a,b] if r["entry"] is not None else [a])
        yield name,r,pair.read(a)[0],pair.read(b if r["entry"] is not None else a)[0],np.array(x["params"])
    constants = old.archive.sim.constants()
    law = motor.weights()
    for r in roster["rows"]:
        i = r["i"]
        a = fresh.trial.path(i,"landing")
        b = fresh.trial.path(i,"join") if r["entry"] is not None else a
        files.extend([a,b])
        data = pair.read(a)[0]
        with fresh.trial.config(i,"landing",law):
            p = old.mechanics(i,data,constants)
        yield "repeat",r,data,pair.read(b)[0],p


def episode(name,r,a,b,p,sim):
    assert a["seed"]==b["seed"]==r["seed"]
    assert a["prefix"]==b["prefix"]
    def tape(t):
        assert not t["trace"][16]["started"] and t["trace"][16]["issued"]==t["prefix"]["origin"]
        return np.array([v["issued"] for v in t["trace"][16:]])/(360./4096)
    x,y = tape(a),tape(b)
    u = np.array([x,y,np.broadcast_to(x[0],x.shape)])
    assert np.array_equal(u,np.rint(u))
    config = pair.fit.law.calibration("constant",p[109],2.,0.)
    h = np.array([sim(pair.fit.timing.desynchronize(p,j),u,config) for j in range(-6,7)])
    for k,z in enumerate((a,b)):
        ref = old.archive.sim.values(z["contacts"])
        contacts = h[6,k]
        np.testing.assert_allclose(contacts[contacts[:,3]>0,:5],np.array(ref).reshape(-1,5),
                                   rtol=0.,atol=1.e-7)
    def stop(z):
        return next((t["obs"]["now"] for t in z["trace"] if t["stopped"]),float("inf"))
    # Give stillness the benefit of the full physical record, with no optical cutoff.
    deadlines = np.array([stop(a),stop(b),float("inf")])[:,None,None]
    scores = tally(h.transpose(1,0,2,3),deadlines)
    out = dict(panel=name,seed=r["seed"])
    for j,k in enumerate(("landing","join","still")):
        if j!=2:
            np.testing.assert_array_equal(scores["primary"][j],r[k]["phases"])
            assert scores["rises"][j,6]==r[k]["rises"]
        out[k] = dict(nominal={s:data[j,6] for s,data in scores.items()},
                      floor={s:data[j].min() for s,data in scores.items()},
                      tape=h[6,j,h[6,j,:,3]>0,:5])
    return out


def main():
    files = [Path(__file__),ROOT/"PROTOCOL.md",bank.CACHE,PREVIOUS,fresh.RESULT,
             *(Path(m.__file__) for m in (bank,fresh,fresh.trial,motor,old,old.films,pair,pair.fit,
                                          pair.fit.timing,pair.fit.law,old.archive.sim))]
    rows = []
    with pair.runtime() as (_,sim):
        for item in records(files):
            rows.append(episode(*item,sim))
            if len(rows)%12==0:
                print(len(rows),pair.cpu(),flush=True)
    assert len(rows)==120
    sessions.base.write(RESULT,dict(rows=rows,cpu=pair.cpu(),pins=films.src.pins(files)))


if __name__=="__main__":
    main()
