"""Replay earlier skills at identical physical arrivals to isolate drift across TT615."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import tt613_online_forecast as T, tt615_fresh_transfer as fresh, tt610_fast_practice as quick
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

A = T.A
ROOT = Path("artifacts/tt616_retained_shots")
PLAN = ROOT/"protocol.json"
ROLES = ("then","pre","post","equal")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    fresh.check()
    latest = fresh.path("carry",23)
    assert _read(latest)["complete"]
    cases = []
    paths = [Path(__file__),Path(quick.__file__),Path(A.__file__),fresh.PLAN,latest,T.PLAN]
    for i in range(24):
        f = T.path("carry",i)
        paths.append(f)
        z = _read(f)
        bank = T.Memory("carry",z["start"])
        visits = T.forecast.archive.records(f,"carry")
        assert len(visits)>=min(2,z["returns"]+1)
        for k,c in enumerate(visits[:2]):
            point = z["points"][c["point"]]
            v = point["credit"][c["leg"]]
            assert point["windows"][c["leg"]]["memory"]==digest_json(bank.state())
            cases.append(dict(c,streak=i,order=k,legal=v["legal"],then=bank.state(),onset=v["onset"]))
            bank.update(v["eligibility"],v["legal"])
    p = dict(cases=cases,pre=_read(fresh.PLAN)["start"],post=_read(latest)["end"],
             equal=T.Memory("frozen").state(),pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
             question="Did experience on TT615 lose individual earlier shots? First two actual offers where present "
                      "on every TT613 carry start with the recorded approach fixed. Reproduce then-live command "
                      "sequence through contact. Compare frozen memory before and after TT615 with equal forecasts. "
                      "Require no lost pre successes and no loss vs original paid count at either order. "
                      "Check paired losses, rescues, and overlapping failures. Shot retention only, no game claim.")
    _write(PLAN,p)
    print(len(cases))


class Readout:
    # The same command method with the already-computed stock and onset from
    # the public prefix replay. The short grader handles camera and body ticks.
    def __init__(self,model,state):
        self.actor = T.Player.__new__(T.Player)
        self.actor.__dict__.update(clock=SimpleNamespace(command=lambda *a:None,prior=SimpleNamespace(age=0)),
            memory=T.Memory("frozen",state),active=None,model=model,window=T.deque(maxlen=T.H),
            changed=0,tick=0,extra_cpu=0.,windows=[])
    def __call__(self,unused,x,q,ref,stride,lo,hi,u,prev):
        self.actor.base = SimpleNamespace(command=lambda *a:u)
        self.actor.past = prev
        return self.actor.command(x,q,ref,stride,lo,hi)


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p["pins"].items())
    fresh.check()
    return p


def run(part):
    p = check()
    A.S.C.worker([part])
    with np.load(T.forecast.MODEL) as data:
        model = T.forecast.Forecast(data)
    with patch.object(A.S.M.C.core,"draw",A.DRAW), A.S.C.NEAR.local.partner.enabled([]):
        for i in range(part,len(p["cases"]),3):
            c = p["cases"][i]
            dest = ROOT/f"trial-{i:02}.json.gz"
            if dest.exists():
                assert _read(dest)["protocol"]==_hash(PLAN)
                continue
            s = A.snapshot(c)
            assert s and s["cut"]["t"]==c["onset"], (i,c["id"])
            old = A.grade_record(c["origin"],c["point"])
            results = {}
            for r in ROLES:
                actor = Readout(model,c["then"] if r=="then" else p[r])
                results[r] = quick.short_grade(c,s,actor)
            v = results["then"]
            assert v["legal"]==c["legal"]
            touch = old["placements"]["delivered"][c["leg"]]["near_contact"]
            n = min(26,len(v["commands"]),(touch["step"] if touch else c["late"])-c["onset"])
            assert n>0 and v["commands"][:n]==old["actions"][c["onset"]:c["onset"]+n],(i,n)
            _write(dest,dict(protocol=_hash(PLAN),i=i,cut=s["cut"],prefix_s=s["prefix_s"],
                             exact_commands=n,roles=results))
            print(i,c["id"],[int(z["legal"]) for z in results.values()],flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2"])
    v = ap.parse_args().mode
    design() if v=="design" else run(int(v))
