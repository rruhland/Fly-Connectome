"""Recover the missing TT573 history from exact native prefixes before grading uncertainty."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
import sys

from . import tt706_uncertainty_room as Q, tt573_expanded_course as X
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

B,E,A = Q.B,Q.E,X.A
ROOT = Path("artifacts/tt707_full_window")
PLAN = ROOT/"protocol.json"


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    cases = X.check()["practice"]
    files = [Path(__file__),Path(Q.__file__),Q.PLAN,Path(A.__file__),X.PLAN,
             *[Path(c["origin"]) for c in cases]]
    _write(PLAN,dict(cases=cases,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="TT706 ten-sample shortcut agreed on 138/148. Restore all 24 earlier samples by "
        "reissuing each original TT573 prefix through the cue with live camera and encoder history. "
        "Require exact public cut, signed command digest and historical event prefix. Attach these "
        "14 preceding records to each of the 13 interventions. Recheck TT643 practice with all "
        "24 samples. Rank physically paid against failed commands per physical root at cue+10. "
        "Retrospective only. Preserve all TT706 comparisons and thresholds.",
        gate="Require 148/148 TT643 nominal label parity with cost agreement to 1e-8 before "
        "scoring. Apply TT706 room gate without changing it. If no room stop before extra trials."))


def check():
    p = _read(PLAN)
    for v in (p,_read(Q.PLAN)):
        assert all(_hash(Path(k))==y for k,y in v["pins"].items())
    return p


def capture(c):
    a,(wide,rig,stride,lo,hi) = A.S.M.WORLD[0]
    src = A.grade_record(c["origin"],c["point"])
    cut = _read(B.source(c["index"],0))["cut"]
    a.launch(src["shot"],card=src["card"])
    a.partner.reset(seed=src["card"]["seed"])
    eye = A.roi.observer(rig,a.control_dt,False,wide)
    ref = np.asarray(_read(A.S.C.NEAR.source.PLAN)["ready"])
    history = []
    stop = cut["t"]
    assert stop>=14 and digest_json(src["actions"][:stop])==cut["prefix"]
    for t in range(stop+1):
        q = a.joints.copy()
        _,x,_,_,_ = eye.step(t,wide,q)
        if t>=stop-14:
            history.append(dict(t=t,q=q.tolist(),x=None if x is None else x.tolist(),ref=ref.tolist()))
        if t==stop:
            break
        u = np.array(src["actions"][t])
        _,_,done,cap,_ = a.exchange(u,A.S.MP.FAR_COMMAND)
        assert not done and not cap
        ref = np.clip(ref+stride*u,lo,hi)
    assert A.receipts.prefix_digest(a.events,stop)==A.receipts.prefix_digest(src["events"],stop)
    assert all(history[-1][k]==cut[k] for k in ("q","x","ref","t")) and history[-2]["q"]==cut["prev"]
    return history[:-1]


def full(g,h,actions,limits):
    ref = E.T.fast.load_state(g,h,24)
    goals = E.T.fast.nominal.goals(ref,np.array(actions),*limits)
    loss,ok,*_ = g.trial([goals],long=True)
    assert np.isfinite(loss[0])
    return float(loss[0]),bool(ok[0])


def run(part):
    p = check()
    A.S.C.worker([part])
    for c in p["cases"][part::4]:
        f = ROOT/f'prefix-{c["index"]:02}.json.gz'
        if f.exists():
            assert _read(f)["protocol"]==_hash(PLAN)
            continue
        start = process_time()
        with patch.object(A.S.M.C.core,"draw",A.DRAW), A.S.C.NEAR.local.partner.enabled([]):
            history = capture(c)
        _write(f,dict(protocol=_hash(PLAN),i=c["index"],history=history,cpu=process_time()-start))
        print(c["index"],flush=True)


def report():
    p = check()
    limits = E.limits()
    samples = list(E.records("practice"))
    files = {}
    prefix = 0.
    with E.E.grade_environment() as g:
        start = process_time()
        assert len(samples)==148
        for v in samples:
            loss,ok = full(g,v["history"],v["actions"],limits)
            assert ok==v["grade"]["ok"][0] and abs(loss-v["grade"]["loss"][0])<1.e-8
        warm = process_time()-start
        rows = []
        for c in p["cases"]:
            i = c["index"]
            f = ROOT/f"prefix-{i:02}.json.gz"
            h = _read(f)
            assert h["protocol"]==_hash(PLAN) and h["i"]==i
            files[f.name] = _hash(f)
            prefix += h["cpu"]
            src = [_read(B.source(i,j)) for j in range(13)]
            assert all(v["case"]==c["id"] and v["intent_index"]==j and v["cut"]==src[0]["cut"]
                       and v["target"]["incoming"]==c["arrival"] for j,v in enumerate(src))
            paid = np.array([v["target"]["legal"] for v in src])
            cost,labels = zip(*[full(g,h["history"]+v["public_suffix"][:11],v["actual_suffix"][10:31],limits)
                                for v in src])
            rows.append(dict(i=i,parent=c["parent_id"],width=c["width"],paid=paid.tolist(),cost=cost,labels=labels,
                             **Q.compare(paid,np.array(labels),np.array(cost))))
        cpu = process_time()-start
    stats = {key:Q.aggregate(rows,key) for key in ("all","matched")}
    result = dict(stats=stats,parity=148,warm=warm,cpu=cpu,prefix=prefix,advance=any(v["room"] for v in stats.values()))
    print(result)
    _write(ROOT/"summary.json",dict(result,protocol=_hash(PLAN),files=files,rows=rows))


if __name__=="__main__":
    cmd = sys.argv[1]
    if cmd in ("design","report"):
        globals()[cmd]()
    else:
        run(int(cmd))
