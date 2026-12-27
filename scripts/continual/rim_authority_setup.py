"""CL1880. Reusable graded mechanical starts. Never import in an actor."""
from contextlib import contextmanager
from pathlib import Path
import numpy as np

from . import entry_repeat as repeat, cycle_entry_run as adapter
from . import cycle_entry_score as prior, entry_repeat_score as latest
from .rebound_drive_setup import CACHE
from .cycle_entry import PLAYER, sessions, old, governor, films, pair, donor, folder, config, weights

ROOT = Path("artifacts/cl1880_rim_authority")
BANK = ROOT/"states.json.gz"
PROTOCOL = ROOT/"PROTOCOL.md"


def inputs():
    return [PROTOCOL,Path(__file__),prior.RESULT,latest.RESULT,CACHE,
            *repeat.inputs(),*(Path(m.__file__) for m in (old,old.films,old.audit,pair,pair.common,
                                  pair.fit,prior,latest,adapter,governor.verify,governor.screen.motor))]


@contextmanager
def environment(name,i,law):
    if name=="repeat":
        with repeat.config(i,"join",law):
            yield
    else:
        with adapter.configured(),config(name,i,law):
            yield


def path(name,i,eligible):
    if name=="repeat":
        return repeat.path(i,"join" if eligible else "landing")
    if eligible:
        return folder(name,i)/f"active-{i%24}.json.gz"
    return donor(name,i)


def examples():
    a,b,c = (pair.read(f) for f in (prior.RESULT,latest.RESULT,CACHE))
    for item in (a,b,c):
        assert films.src.pins(list(map(Path,item["pins"])))==item["pins"]
    for d,r in zip(c["bank"],a["rows"],strict=True):
        assert r["seed"]==d["seed"]
        yield r["panel"],r,d
    for r in b["rows"]:
        yield "repeat",r,None


def prepare(slot,row,p,state,law,fit):
    e = pair.example(slot,row,p,"active")
    x = PLAYER.fit.apply(e,pair.fit.baseline(e),PLAYER.fit.basis(e),
                         PLAYER.fit.projection(e["frames"]),np.array(law["landing"])[None])[0]
    x,j,clock,_ = governor.screen.control(x,e["frames"],"governed",fit)
    if j is not None:
        assert j+e["r"]["start"]+1==prior.study.entry(row)
        np.testing.assert_allclose(clock[:,:2],[[t["discovery"][k] for k in ("phase","period")]
                                    for t in e["frames"][j:]],rtol=0,atol=1.e-8)
    e.update(x=x,state=state,switch=j,cycle=clock)
    return e


def verify(e,row,reference,play,sim):
    p, = e["p"]
    u,q = play(p,e,e["x"][None],e["state"][None].copy())
    pair.common.validate(e,u)
    np.testing.assert_array_equal(u[0],e["tape"])
    np.testing.assert_allclose(q[0],[t["measured"][1:4] for t in row["trace"][16:]],rtol=0,atol=1.e-8)
    h = sim(p,u,e["setup"])[0]
    np.testing.assert_allclose(h[h[:,3]>0,:5],np.array(e["r"]["expected"]).reshape(-1,5),rtol=0.,atol=1.e-7)
    n,z = pair.common.grade(sim,e,u)
    for v,k in ((n,"phases"),(z,"high_phases")):
        np.testing.assert_array_equal(v[:,0],reference[k])


def main():
    files = inputs()
    law,fit = weights(),governor.screen.weights()
    constants = old.archive.sim.constants()
    data = []
    with pair.runtime() as (play,sim):
        for name,r,d in examples():
            i,seed = r["i"],r["seed"]
            source = path(name,i,r["entry"] is not None)
            files.append(source)
            row, = pair.read(source)
            assert row["seed"]==seed
            with environment(name,i,law):
                if d is None:
                    p,state = old.mechanics(i,row,constants),old.audit.initial(row)["table"]
                else:
                    p,state = np.array(d["params"]),np.array(d["state"])
                e = prepare(i%24,row,p,state,law,fit)
                verify(e,row,r["join"],play,sim)
            data.append(dict(name=name,i=i,seed=seed,entry=r["entry"],file=str(source),
                             params=p,state=state))
            if i%8==7:
                print(name,i,pair.cpu(),flush=True)
    assert len(data)==120
    sessions.base.write(BANK,dict(records=data,pins=films.src.pins(files),cpu=pair.cpu()))


def batch():
    data = pair.read(BANK)
    assert films.src.pins(list(map(Path,data["pins"])))==data["pins"]
    law,fit = weights(),governor.screen.weights()
    for d in data["records"]:
        r, = pair.read(Path(d["file"]))
        with environment(d["name"],d["i"],law):
            e = prepare(d["i"]%24,r,np.array(d["params"]),np.array(d["state"]),law,fit)
        yield d,e,r


if __name__=="__main__":
    main()
