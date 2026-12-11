"""Does a direct two-rate joint learner improve retained TT553 on different later balls?"""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt573_expanded_course as archive, tt607_joint_segments as pupil
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

A = pupil.A
ROOT = Path("artifacts/tt609_segment_transfer")
PLAN = ROOT/"protocol.json"
ROLES = ("blend","flat")


class Flat:
    """Abolish intermediate timing while preserving predicted group displacement."""
    def __init__(self,memory):
        self.memory = memory

    def query(self,key):
        x,y = self.memory.query(key)
        return np.stack([.4*x+.6*y]*2)


def design():
    ROOT.mkdir(exist_ok=True)
    data = pupil.check()
    prior = [_read(pupil.ROOT/f'{c["id"]}.json') for c in data["cases"]]
    wins = [r["roles"]["blend"]["legal"] for r in prior]
    if sum(w for w,r in zip(wins,prior) if r["source"]["legal"])<7 or sum(
            w for w,r in zip(wins,prior) if not r["source"]["legal"])<3:
        raise ValueError("No transfer authorization")
    used = set(data["sources"]) | {r["id"] for r in prior}
    cases = [c for c in _read(archive.PLAN)["practice"] if c["origin_role"]=="tt553" and c["leg"]>0]
    assert len({c["parent_id"] for c in cases})==len(cases)==32
    assert not any({c["id"],c["parent_id"]}&used for c in cases)
    paths = [Path(__file__),pupil.PLAN,pupil.MODEL,archive.PLAN]
    for c in cases:
        paths.extend([archive.dest(c,0),Path(c["origin"])])
    p = dict(cases=cases,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
             roles=ROLES,description="All historical TT573 TT553 later receivers. Same TT607 movement learner, "
             "50% mix with TT553, control removes intermediate timing at unchanged predicted displacement. "
             "Target is genuine gain on paid versus missed, prior baseline checked against signed source. "
             "Advance if >=3 of 8 faults repaired, <=1 of 24 paid lost and no net loss in number of next legal returns "
             "compared with TT553. Attribute to intermediate timing only if also beating flat on current legal count.")
    if PLAN.exists() and p!=_read(PLAN):
        raise ValueError("Changed assignment")
    _write(PLAN,p)


def check():
    p = _read(PLAN)
    pupil.check()
    assert all(_hash(Path(f))==h for f,h in p["pins"].items())
    return p


def baseline(c):
    r = _read(archive.dest(c,0))
    p = _read(Path(c["origin"]))["points"][c["point"]]
    t = r["cut"]["t"]
    assert r["scorable"] and r["cut"]["prefix"]==digest_json(p["actions"][:t])
    assert r["actual_suffix"]==p["actions"][t:t+len(r["actual_suffix"])]
    assert r["target"]==A.receipts.pair_result(r,c["leg"])==A.receipts.pair_result(p,c["leg"])
    assert r["target"]["incoming"]==c["arrival"]
    return r


def run(part):
    p = check()
    with np.load(pupil.MODEL) as data:
        model = pupil.Memory(data["x"],data["y"])
    A.S.C.worker([part])
    for c in p["cases"][part::3]:
        dest = ROOT/f'{c["id"]}.json'
        if dest.exists():
            assert _read(dest)["protocol"]==_hash(PLAN)
            continue
        ref = baseline(c)
        start = process_time()
        with patch.object(A.S.M.C.core,"draw",A.DRAW), A.S.C.NEAR.local.partner.enabled([]):
            s = A.snapshot(c)
            assert s["cut"]==ref["cut"]
            out = dict(protocol=_hash(PLAN),id=c["id"],source=ref["target"],roles={})
            for role in ROLES:
                actor = pupil.Stroke(model if role=="blend" else Flat(model),True)
                with patch.object(A.skill,"direct",actor):
                    r = A.branch(c,"student",None,{"student":None},s)
                assert r["scorable"] and r["target"]["incoming"]==c["arrival"] and actor.predictions
                f = ROOT/f'{c["id"]}-{role}.json.gz'
                _write(f,dict(r,role=role,id=c["id"],protocol=_hash(PLAN),predictions=actor.predictions))
                out["roles"][role] = dict(r["target"],sha256=_hash(f))
        out["cpu"] = process_time()-start
        _write(dest,out)
        print(c["id"],out["source"]["legal"],[v["legal"] for v in out["roles"].values()],round(out["cpu"],2),flush=True)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("stage",choices=("design","run"))
    cli.add_argument("--part",type=int,choices=range(3),default=0)
    args = cli.parse_args()
    design() if args.stage=="design" else run(args.part)
