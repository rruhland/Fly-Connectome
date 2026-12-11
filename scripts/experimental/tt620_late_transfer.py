"""Generalization of averaged late references to the 43 original TT613 first/second offers."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch
import numpy as np

from . import tt619_late_memory as L, tt616_retained_shots as prior
from .tt4_transfer_trial import _read, _write, _hash

A = L.A
S = A.S
ROOT = Path("artifacts/tt620_late_transfer")
PLAN = ROOT/"protocol.json"


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = prior.check()
    q = L.check()
    summary = L.ROOT/"summary.json"
    assert _read(summary)["counts"]["mean"]["passed"]
    assert not {c["id"] for c in q["cases"]}.intersection(c["id"] for c in p["cases"])
    paths = [Path(__file__),Path(L.__file__),L.PLAN,summary,prior.PLAN,prior.ROOT/"summary.json"]
    paths.extend(sorted(prior.ROOT.glob("trial-*.json.gz")))
    out = dict(cases=p["cases"],pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
               method="Same late reference mean. All earlier TT616 assignments. Use the original online TT613 "
                      "memory as of each onset. Require unchanged cue and 10 issued commands then grade with "
                      "the same live short grader. Count all first and second offers separately. No fitting.",
               advance="Require at least 4/10 failures repaired, at most 1 loss of 33 prior successes, "
                       "no negative net at either order, then test native full games. If combined misses, "
                       "advance opening-only only for >=3/5 repaired and zero lost of 19 first offers.")
    _write(PLAN,out)


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p["pins"].items())
    L.check()
    return p


def run(part):
    p = check()
    S.C.worker([part])
    with np.load(L.BANK) as data,np.load(L.T.forecast.MODEL) as teacher:
        bank,model = L.Library(data),L.T.forecast.Forecast(teacher)
    for i in range(part,len(p["cases"]),4):
        f = ROOT/f"trial-{i:02}.json.gz"
        if f.exists():
            assert _read(f)["protocol"]==_hash(PLAN)
            continue
        c = p["cases"][i]
        old = _read(prior.ROOT/f"trial-{i:02}.json.gz")
        original = old["roles"]["then"]
        action = L.Movement(model,c["then"],bank,"mean")
        with patch.object(S.M.C.core,"draw",A.DRAW),S.C.NEAR.local.partner.enabled([]):
            s = A.snapshot(c)
            assert s["cut"]==old["cut"],i
            v = prior.quick.short_grade(c,s,action)
            assert v["commands"][:10]==original["commands"][:10] and v["observed"][:11]==original["observed"][:11]
            _write(f,dict(protocol=_hash(PLAN),i=i,grade=v,packet=action.packet,ids=action.ids,
                          prefix_s=s["prefix_s"],cut=s["cut"]))
            print(i,c["id"],int(c["legal"]),int(v["legal"]),flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2","3"])
    arg = ap.parse_args().mode
    design() if arg=="design" else run(int(arg))
