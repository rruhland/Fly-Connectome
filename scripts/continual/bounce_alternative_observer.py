"""CL1770. Verify paired camera-feedback trials and reissue actual motions."""
import gzip
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import bounce_alternative as motor, bounce_alternative_trial as setup
from .bounce_alternative_trial import MODES, ROOT, SERIES


def grade(previous,engines,index,row,mode,state,p,w):
    base = previous.train
    play,sim,triplet = engines
    film = previous.films.film(previous.trial.group(index),p,row,mode,previous.archive.sim)
    e = base.films.film.example(film,row,"recent",w)
    e.update(p=[p],setup=base.fit.law.calibration("constant",p[109],2.,0.))
    bank = state[None].copy()
    u,q = play(p,e,base.fit.baseline(e)[None],bank,learning="fixed" if mode=="frozen" else "carry")
    if mode=="frozen":
        np.testing.assert_array_equal(bank[0],state)
    previous.common.validate(e,u)
    np.testing.assert_array_equal(u[0],e["tape"])
    np.testing.assert_allclose(q[0],[t["measured"][1:4] for t in row["trace"][16:]],
                               atol=1.e-8,rtol=0)
    h = triplet(p,u,e["setup"])
    actual = sim(p,u,e["setup"])
    np.testing.assert_array_equal(actual[0,:,:6],h[1,0,:,:6])
    np.testing.assert_allclose(actual[0,actual[0,:,3]>0,:5],np.array(film["expected"]).reshape(-1,5),
                               atol=1.e-7,rtol=0)
    n,high = motor.grades(base,h,e["deadline"])
    clock,strong = previous.common.grade(sim,e,u)
    for mm,nominal,shifted in ((45,n,clock),(50,high,strong)):
        assert previous.check.count(row,mm)==nominal[1,0]==shifted[6,0]
    return dict(velocity=n[:,0],strong_velocity=high[:,0],clock=clock[:,0],strong_clock=strong[:,0],
                disturbed=h[:,0,:4],start=film["start"],stop=film["stop"],deadline=e["deadline"],
                model_change=float(np.linalg.norm(bank[0,:24]-state[:24])))


def one(previous,engines,j,files,constants,w):
    number,i = divmod(j,SERIES)
    trial = previous.trial
    with setup.series(trial,number),patch.object(previous,"ROOT",trial.ROOT):
        batch,proof,ends,states = {},{},{},{}
        for mode in MODES:
            r,proof[mode],ends[mode],states[mode] = previous.verify(i,mode,files)
            assert r["seed"] == setup.FIRST+j and "updates" in proof[mode]
            batch[mode] = [r]
        np.testing.assert_array_equal(states["prior"],states["frozen"])
        base,control = [batch[key][0] for key in MODES]
        assert all(base[k] == control[k] for k in ("prefix","warm","idle","cue"))
        first = previous.check.check.difference(base,control,True)
        g = trial.group(i)
        if i>=20:
            assert first is None
            assert all(d[0]["level"] is None and not any(t["started"] for t in d[0]["trace"])
                       for d in batch.values())
            return dict(seed=r["seed"],series=number,group=g,level=None,proof=proof)
        p = previous.mechanics(i,base,constants)
        with trial.config(i):
            item, = previous.check.compare(g,batch,ends)
        for mode in MODES:
            item[mode].update(grade(previous,engines,i,batch[mode][0],mode,states[mode],p,w))
        assert item["frozen"]["diff"] == first
        first_image = next((a["i"] for a,b in zip(base["trace"],control["trace"],strict=True)
                            if a["obs"] != b["obs"]),None)
        assert first_image is None or (first is not None and first_image>first)
        item.pop("base")
        item.pop("kind")
        item.update(series=number,slow=(i//2+i//4)%2==0,first=first,first_image=first_image,
                    proof=proof,params=p)
        return item


def path(start,end):
    return ROOT/f"verify-{start}-{end}.json.gz"


def run(start,end):
    from . import drive_choice_score as previous
    assert 0<=start<end<=2*SERIES
    files = [*setup.sources(previous.trial),*previous.inputs(),Path(previous.__file__),
             Path(__file__),Path(motor.__file__),Path(previous.check.check.__file__)]
    constants = previous.archive.sim.constants()
    w = np.array(json.loads(previous.run.BASE.read_bytes())["models"]["free"]["w"])
    rows = []
    with motor.runtime(previous.train) as engines:
        for j in range(start,end):
            item = one(previous,engines,j,files,constants,w)
            rows.append(item)
            print("verified",j,motor.cpu(),flush=True)
    cpu = sum(r["proof"][k]["cpu"] for r in rows for k in MODES)
    output = dict(rows=rows,generation=cpu,verification=motor.cpu(),pins=previous.src.pins(files))
    with path(start,end).open("xb") as f:
        data = json.dumps(output,allow_nan=False,default=lambda v:v.tolist()).encode()
        f.write(gzip.compress(data,mtime=0))


if __name__=="__main__":
    run(*map(int,sys.argv[1:]))
