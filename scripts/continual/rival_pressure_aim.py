"""CL2000. Learn the same outcome with a smaller cross-court angle."""
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np

from . import rival_pressure as policy, rival_pressure_compare as prior
from .rival_pressure import ROOT,PRACTICE

PLAN=ROOT/"AIM.md"


def train(data):
    initial=policy.train(data)
    z=data["z"]
    legal=data["legal"].astype(bool)
    costs=z[legal[:,:1]&~legal]
    penalty=np.eye(11)*.052+.042*costs.T@costs/max(1,len(costs))
    desired=np.array([.20,.4,-.29,.12,.17,-.002])
    change=initial.effect/initial.scale
    delta=np.linalg.solve(change@change.T+penalty,change@(desired/initial.scale))
    delta/=max(np.max(np.abs(delta))/1.45,np.linalg.norm(delta)/2.,1.)
    return replace(initial,direction=delta)


def run(panel):
    from . import rival_symmetry_match as match
    write=match.store
    source=ROOT/f"local-{panel}.json.gz"
    with np.load(PRACTICE) as data:
        arm=train(data)
    def save(path,files,**kwargs):
        old=match.archive.read(source,files)
        for a,b in zip(old["rows"],kwargs["rows"],strict=True):
            for k in ("index","public","weight","next_ok"):
                assert a[k]==b[k]
            assert a["result"]["stock"]==b["result"]["stock"]
        files.update([Path(__file__),PLAN,source])
        write(ROOT/f"aim-{panel}.json.gz",files,**kwargs)
    with patch.object(policy,"train",lambda data:arm),patch.object(match,"store",save):
        prior.compare(panel)


if __name__=="__main__":
    run(sys.argv[1])
