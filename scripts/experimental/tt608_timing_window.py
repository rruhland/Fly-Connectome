"""Do movements robust to signed timing perturbations transfer to nearby arrivals?"""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt583_neighboring_arrivals as course, tt462_streak_witness as W
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT = Path("artifacts/tt608_timing_window")
PLAN = ROOT/"protocol.json"
A = course.A
S = A.S


def retime(tape,phase,start,stride,lo,hi):
    """Track a time-warped cumulative reference under the original position/rate rails."""
    u = np.asarray(tape)
    if not phase:
        return u.copy()
    assert phase in (-1,1) and len(u)>=26 and np.isfinite(u).all()
    path = np.vstack([np.zeros(u.shape[1]),u.cumsum(axis=0)])
    goal = path[8+phase]
    if np.max(np.abs(goal))>6.4+1e-9:
        return None
    lower,upper = (lo-start)/stride,(hi-start)/stride
    if np.any(goal<lower-1e-8) or np.any(goal>upper+1e-8):
        return None
    head = [path[0]]
    for tick in range(1,9):
        t = tick*(8+phase)/8
        j = int(t)
        desired = path[j]+(t-j)*u[j]
        # The first eight commands meet the exact reference at original tick 7 or 9.
        low = np.maximum(np.maximum(lower,head[-1]-.8),goal-.8*(8-tick))
        high = np.minimum(np.minimum(upper,head[-1]+.8),goal+.8*(8-tick))
        assert np.all(low<=high+1e-8)
        head.append(np.clip(desired,low,high))
    changed = np.vstack([np.diff(head,axis=0),u[8+phase:]])
    assert np.max(np.abs(changed))<=.80000001
    refs = start+np.cumsum(changed,axis=0)*stride
    assert np.all(refs>=lo-1e-8) and np.all(refs<=hi+1e-8)
    np.testing.assert_allclose(refs[7:],start+path[8+phase:]*stride,atol=1e-8,rtol=0.)
    return changed


def design():
    ROOT.mkdir(exist_ok=True)
    chosen = []
    pins = [Path(__file__),course.PLAN,course.expanded.PLAN,A.receipts.rails.CALIBRATION]
    for i,c in enumerate(_read(course.PLAN)["families"]):
        modes = []
        for k in (1,2,4):
            f = course.expanded.dest(c,k)
            pins.append(f)
            if _read(f)["target"]["legal"]:
                modes.append(k)
        if modes:
            chosen.append(dict(i=i,c=c,modes=modes))
            pins.append(Path(c["origin"]))
    assert sum(len(d["modes"]) for d in chosen)==20
    p = dict(families=chosen,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in pins},
             scope="Diagnostic only. Score the center and the same issued movement one tick ahead and behind "
                   "from clock eight onward. Keep every reachable trajectory and list infeasible displacements. "
                   "Evaluate existing TT583 neighboring trials after classifying the center.",
             gate="Require at least five laws each with and without two successful shifts, at least .15 higher "
                  "mean per-law neighboring success for stable laws, and positive mean difference within families "
                  "containing both classes. Infeasible or unresolved probes belong to neither class.")
    if PLAN.exists() and p!=_read(PLAN):
        raise ValueError("Changed assignment")
    _write(PLAN,p)


def shoot(a,c,u,original,phase):
    leg = c["leg"]
    for j,v in enumerate(u):
        _,_,end,cap,info = a.exchange(v,S.MP.FAR_COMMAND)
        if end or cap or any(e["kind"]=="legal_return" and e["side"]==1 for e in info["events"]):
            break
    awards = rally_outcomes(a.events)
    assert len(awards)==leg+1
    placed = a.point_placements()
    delivery = placed["delivered"][leg]
    assert A.receipts.arrival(a.events,delivery)==c["arrival"]
    if phase==0:
        assert awards[leg]["legal"] and digest_json(a.events)==digest_json(original["events"][:len(a.events)])
        assert np.array_equal(u[:j+1],original["actual_suffix"][:j+1])
    return dict(phase=phase,legal=awards[leg]["reward"],n=j+1,events=a.events,
                signed=u[:j+1].tolist(),touch=delivery["near_contact"] is not None)


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p["pins"].items())
    ready = _read(S.C.NEAR.source.PLAN)["ready"]
    calibration = list(map(np.asarray,_read(A.receipts.rails.CALIBRATION)["rows"][0]["record"]["calibration"]))
    with S.C.speed.fast_court(), W.court(ready) as (a,_), patch.object(S.M.C.core,"draw",A.DRAW):
        for d in p["families"]:
            c,i = d["c"],d["i"]
            f = ROOT/f'family-{i:02}.json.gz'
            if f.exists():
                assert _read(f)["protocol"]==_hash(PLAN)
                continue
            start = process_time()
            src = A.grade_record(c["origin"],c["point"])
            records = []
            with S.C.NEAR.local.partner.enabled([]):
                a.launch(src["shot"],card=src["card"])
                a.partner.reset(seed=src["card"]["seed"])
                for m,k in enumerate(d["modes"]):
                    orig = course.archive(c,k)
                    cut = orig["cut"]
                    if m==0:
                        prefix = src["actions"][:cut["t"]]
                        for u in prefix:
                            a.exchange(u,S.MP.FAR_COMMAND)
                        state = A.State(a)
                    assert cut["prefix"]==digest_json(prefix)
                    trials = []
                    for phase in (0,1,-1):
                        state.restore(a)
                        assert np.array_equal(a.joints,cut["q"])
                        changed = retime(orig["actual_suffix"],phase,np.array(cut["ref"]),*calibration)
                        if changed is None:
                            trials.append(dict(phase=phase,infeasible=True,legal=None))
                        else:
                            trials.append(shoot(a,c,changed,orig,phase))
                    records.append(dict(k=k,trials=trials,prefix=cut["prefix"]))
                    print(i,k,[z["legal"] for z in trials],flush=True)
            _write(f,dict(protocol=_hash(PLAN),rows=records,cpu=process_time()-start))


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("stage",choices=("design","run"))
    design() if ap.parse_args().stage=="design" else run()
