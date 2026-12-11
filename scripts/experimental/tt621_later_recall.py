"""One direct replication of the later-offer subgroup on distinct TT553 arrivals."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import tt619_late_memory as L, tt620_late_transfer as history, tt609_segment_transfer as old
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path("artifacts/tt621_later_recall")
PLAN = ROOT/"protocol.json"
A,S = L.A,L.S


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    earlier = history.check()["cases"]+L.check()["cases"]
    cases = old.check()["cases"]
    assert all(c["leg"]>0 for c in cases) and len(cases)==32
    assert not {c["arrival"] for c in earlier}.intersection(c["arrival"] for c in cases)
    summary = history.ROOT/"summary.json"
    results = _read(summary)
    assert not results["both"] and not results["opening"]
    paths = [Path(__file__),Path(old.__file__),Path(L.__file__),old.PLAN,L.PLAN,history.PLAN,summary]
    paths.extend(old.archive.dest(c,0) for c in cases)
    out = dict(cases=cases,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
               scope="TT620 failed both gates but later-only scored 17/19 versus 14. One replication on 32 other "
                     "historical later TT553 arrivals with the identical late averaging law and the retained TT553 "
                     "background. Prior signed actions must match through tick 9. Resume ordinary TT553 after tick 14. "
                     "Play through the following offer or terminal result. No extra motor fitting or alternative gains.",
               gate="Require at least three repairs, at most one loss and at least as many actual following returns "
                    "as archive. If missed stop the unconditional late readout. Keep all assignments.")
    _write(PLAN,out)


class Late(L.Movement):
    def __init__(self,bank):
        self.pupil = lambda unused,x,q,ref,stride,lo,hi,u,prev:u
        self.bank,self.role,self.t = bank,"mean",0
        self.ids = self.packet = None


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    L.check()
    return p


def run(part):
    p = check()
    with np.load(L.BANK) as data:
        bank = L.Library(data)
    S.C.worker([part])
    for c in p["cases"][part::4]:
        f = ROOT/f'{c["id"]}-mean.json.gz'
        if f.exists():
            assert _read(f)["protocol"]==_hash(PLAN)
            continue
        before = old.baseline(c)
        start = process_time()
        actor = Late(bank)
        with patch.object(S.M.C.core,"draw",A.DRAW), S.C.NEAR.local.partner.enabled([]):
            s = A.snapshot(c)
            assert s["cut"]==before["cut"]
            with patch.object(A.skill,"direct",actor):
                r = A.branch(c,"student",None,{"student":None},s)
        assert before["actual_suffix"][:10]==r["actual_suffix"][:10]
        _write(f,dict(r,protocol=_hash(PLAN),id=c["id"],packet=actor.packet,ids=actor.ids,
                      source=before["target"],cpu=process_time()-start))
        assert r["scorable"] and r["target"]["incoming"]==c["arrival"], c["id"]
        print(c["id"],int(before["target"]["legal"]),int(r["target"]["legal"]),flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2","3"])
    v = ap.parse_args().mode
    design() if v=="design" else run(int(v))
