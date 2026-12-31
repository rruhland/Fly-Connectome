from pathlib import Path
import json

import numpy as np
from scripts.continual import active_posture89_score as score
from scripts.continual.active_posture89_score import job,delivery


def test_sources_outcomes_and_bounds():
    d=json.loads(job.OUT.read_bytes())
    assert delivery.pins(map(Path,d["pins"]))==d["pins"]
    for name,r in d["panels"].items():
        assert score.assess(name,set())[0]==r
        for k in job.MODES[:2]:
            x=r[k]
            assert all(np.all(np.array(x[a])<=x[b]) for a,b in
                    zip(["neutral","common","within"],["common","within","each"],strict=True))
        assert r["passes"]==(r["ratio"]>=.5)


def test_targets_are_legal_from_the_first_cue():
    previous=delivery.read(job.previous.ROOT/"coupled.json.gz")["groups"]["legacy"]
    for row in previous:
        for kind in job.MODES:
            pose,u=job.targets(row,kind)
            assert not np.any(u[:,:row["start"]])
            assert np.max(abs(pose[:,None]+u[:,:,1:4]))<=34
            assert np.array_equal(u[len(u)//2],row["command"])
            if kind!="prepared":
                assert not pose.any()
            if row["end"]:
                d=np.diff(u[:,:row["end"]],axis=1,prepend=np.zeros((len(u),1,5)))
                assert np.max(abs(d))<=8
                assert np.max(abs(np.diff(d,axis=1,prepend=np.zeros((len(u),1,5)))))<=4
                assert not np.diff(u[:,row["end"]-1:],axis=1).any()


def test_extreme_outcomes_are_regenerated():
    name="coupled"
    d=delivery.read(job.previous.ROOT/f"{name}.json.gz")
    params,_,k=job.app.setup("desk",5)
    with np.load(job.ROOT/f"{name}.npz") as data:
        for j in (0,4):
            row=d["groups"]["legacy"][40+j]
            for n,mode in enumerate(job.MODES):
                pose,u=job.targets(row,mode)
                for m in (0,4,8):
                    w=job.rig.Court(params[j],k,pose[m],**job.previous.settings(name))
                    np.testing.assert_array_equal(job.stats(w,u[m],row),data["values"][n,40+j,m])
