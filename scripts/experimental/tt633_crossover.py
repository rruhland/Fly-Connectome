"""Native crossover of prior teacher and learner command blocks for diagnostic use only."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt627_delayed_teacher as T
from .tt4_transfer_trial import _read, _write, _hash

S,A = T.S,T.A
ROOT = Path("artifacts/tt633_crossover")
PLAN = ROOT/"protocol.json"
ROLES = ("prep","finish","splice")
WINDOW = 10


def demo(c,name):
    return T.ROOT/f'{c["id"]}-{name}.json.gz'


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    cases = T.check()["cases"]
    paths = [Path(__file__),T.PLAN,T.ROOT/"summary.json",Path(A.__file__),
             *[demo(c,name) for c in cases for name in T.ROLES]]
    _write(PLAN,dict(cases=cases,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        method="Use all nine TT627 arrivals. Cross the first ten commands (student or early teacher) with "
               "the next ten (live student feedback, signed whole-teacher suffix or signed late-teacher suffix). "
               "Retain original diagonals. Replay other combinations with TT553 live throughout, overriding only "
               "the assigned blocks. Use identical motor rates, so tracking references may differ. Revert to "
               "TT553 on optical exit or after twenty. Diagnostic only, no demonstration replay at inference.",
        gate="Of seven teacher wins require four saved by early commands plus feedback to pursue preparation alone. "
             "If instead four are saved by whole suffix alone, test finish prediction. If neither works, measure "
             "how many require matching movements and avoid learning the two independently."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==h for k,h in p["pins"].items())
    T.check()
    return p


def blocks(role,whole,late):
    first = whole[:WINDOW] if role!="finish" else [None]*WINDOW
    last = {"prep":[None]*WINDOW,"finish":whole[WINDOW:20],"splice":late[WINDOW:20]}[role]
    assert len(first)==len(last)==WINDOW
    return first+last


class Override:
    def __init__(self,actions):
        self.actions = iter(actions)

    def __call__(self,unused,x,q,ref,stride,lo,hi,u,prev):
        sent = next(self.actions,None)
        return u if sent is None else np.asarray(sent)


def run(part):
    p = check()
    S.C.worker([part])
    for c in p["cases"][part::3]:
        before = A.grade_record(c["origin"],c["point"])
        old = {k:_read(demo(c,k))["actual_suffix"] for k in T.ROLES}
        assert old["late"][:10]==before["actions"][c["onset"]:c["onset"]+10]
        with patch.object(S.M.C.core,"draw",A.DRAW), S.C.NEAR.local.partner.enabled([]):
            start = process_time()
            s = A.snapshot(c)
            setup = process_time()-start
            assert s["cut"]["t"]==c["onset"]
            for role in ROLES:
                f = ROOT/f'{c["id"]}-{role}.json.gz'
                if f.exists():
                    assert _read(f)["protocol"]==_hash(PLAN)
                    continue
                actor = Override(blocks(role,**old))
                with patch.object(A.skill,"direct",actor):
                    r = A.branch(c,role,None,{role:None},s)
                assert r["scorable"] and r["target"]["incoming"]==c["arrival"]
                assert r["actual_suffix"][:10]==old["late" if role=="finish" else "whole"][:10]
                _write(f,dict(r,protocol=_hash(PLAN),setup=setup))
                print(c["id"],role,r["target"]["legal"],flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2"])
    v = ap.parse_args().mode
    design() if v=="design" else run(int(v))
