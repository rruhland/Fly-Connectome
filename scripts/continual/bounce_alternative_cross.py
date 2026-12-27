"""CL1770. Cross each arm update rule with each rendered history after scoring."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import bounce_alternative as study, bounce_alternative_summary as summary
from .bounce_alternative_trial import FIRST, SERIES, MODES, ROOT

PLAN = ROOT/"CROSS.md"
LOCK = "522fe1f31a9444c10267be53f3c4bd7e6be25af087d9f06b2daa36312f82a234"
OUT = ROOT/"cross.json.gz"
PAIRS = {"coupled":(0,3),"active_history":(0,1),"frozen_history":(2,3)}


def cross(old,engines,weights,trial,files):
    group,i = divmod(trial["seed"]-FIRST,SERIES)
    play,sim,triplet = engines
    p = np.array(trial["params"])
    laws = old.train
    rows = []
    for owner,mode in enumerate(MODES):
        path = ROOT/f"arm-{group}"/f"{mode}-{i}.json.gz"
        files.append(path)
        row, = old.audit.read(path)
        assert row["seed"]==trial["seed"]
        state = old.audit.initial(row)["table"]
        if owner==0:
            common = state
        else:
            np.testing.assert_array_equal(state,common)
        film = old.films.film(trial["group"],p,row,mode,old.archive.sim)
        e = laws.films.film.example(film,row,"recent",weights)
        e.update(p=[p],setup=laws.fit.law.calibration("constant",p[109],2.,0.))
        x = laws.fit.baseline(e)[None]
        u = np.vstack([play(p,e,x,state[None].copy(),learning=k)[0] for k in ("carry","fixed")])
        old.common.validate(e,u)
        np.testing.assert_array_equal(u[owner],e["tape"])
        n,high = study.grades(laws,triplet(p,u,e["setup"]),e["deadline"])
        clock,strong = old.common.grade(sim,e,u)
        for key,values in (("velocity",n),("strong_velocity",high),("clock",clock),("strong_clock",strong)):
            np.testing.assert_array_equal(values[:,owner],trial[mode][key])
        first = next((j for j,a in enumerate(u[0]) if not np.array_equal(a,u[1,j])),None)
        if first is not None:
            assert trial["first"] == row["trace"][16+first]["i"]
        else:
            assert trial["first"] is None
        rows.append(dict(hits=n[1],high=high[1],velocity=n.min(0),strong_velocity=high.min(0),
                         clock=clock.min(0),strong_clock=strong.min(0),pitch=u[:,:,1:4].astype(int)))
    return dict(seed=trial["seed"],**{key:np.concatenate([a[key] for a in rows]) for key in rows[0]})


def effects(scores):
    result = {}
    coupled = scores[:,0]-scores[:,3]
    for name,(i,j) in PAIRS.items():
        delta = scores[:,i]-scores[:,j]
        result[name] = dict(delta=delta.sum(),gains=delta.clip(min=0).sum(),losses=(-delta).clip(min=0).sum(),
                            changed=(delta!=coupled).sum(),sign=(np.sign(coupled)!=np.sign(delta)).sum(),
                            reversed=(coupled*delta<0).sum())
    return dict(total=scores.sum(0),pairs=result)


def main():
    from . import drive_choice_score as old
    assert sha256(PLAN.read_bytes()).hexdigest()==LOCK
    main_trial = json.loads(summary.OUT.read_bytes())
    assert summary.pins(map(Path,main_trial["pins"]))==main_trial["pins"]
    files = [Path(__file__),PLAN,summary.OUT,*summary.FILES,Path(summary.__file__),
             Path(study.__file__),Path(old.__file__),*old.inputs()]
    weights = np.array(json.loads(old.run.BASE.read_bytes())["models"]["free"]["w"])
    rows = []
    with study.runtime(old.train) as engines:
        for p in summary.FILES:
            for trial in json.loads(gzip.decompress(p.read_bytes()))["rows"]:
                if trial["level"] is not None:
                    rows.append(cross(old,engines,weights,trial,files))
    assert len(rows)==40
    stats = {key:effects(np.stack([r[key] for r in rows])) for key in summary.SCORES}
    for key,item in stats.items():
        np.testing.assert_array_equal(item["total"][[0,3]],main_trial["stats"]["all"][key]["total"])
    data = dict(rows=rows,columns=[(a,b) for a in MODES for b in MODES],stats=stats,
                cpu=study.cpu(),pins=summary.pins(files))
    with OUT.open("xb") as f:
        f.write(gzip.compress(json.dumps(data,default=lambda v:v.tolist(),allow_nan=False).encode(),mtime=0))
    print(data["cpu"],stats)


if __name__=="__main__":
    main()
