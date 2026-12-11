"""Benchmark a training-only short receive grader against full live TT573 branches."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt573_expanded_course as archive
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read, _write, _hash
from .tt_rally_credit import rally_outcomes

ROOT = Path("artifacts/tt610_fast_practice")
PLAN = ROOT/"protocol.json"
A = archive.A
S = A.S
MODES = (0,1,2,3,4)


def design():
    ROOT.mkdir(exist_ok=True)
    candidates = _read(archive.PLAN)["practice"]
    eligible = [c for c in candidates if c["lesson"]=="ordinary"]
    cases = []
    for width in ("compact","lateral"):
        cases.extend(sorted((c for c in eligible if c["width"]==width),
                            key=lambda c:digest_json([610,c["parent_id"]]))[:8])
    paths = [Path(__file__),Path(A.__file__),archive.PLAN,Path(archive.T.__file__),A.skill.MODEL]
    paths.extend(archive.dest(c,k) for c in cases for k in MODES)
    p = dict(cases=cases,modes=list(MODES),pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
             scope="Offline training approximation only. Reuse the unmodified public optical trace with live encoders "
                   "until its visible departure or 26 controls. Hold the last joint reference thereafter. "
                   "Compare against the same short grader with live vision until departure. Stop on the first target award.",
             gate="Require all live short-grader labels to match and at least 95 percent cached agreement on nonzero "
                  "movements, no more than one false win, and twofold lower CPU than the live short grader for screening. "
                  "Always recheck accepted actions with live optics and real continuation.")
    if PLAN.exists() and p!=_read(PLAN):
        raise ValueError("Changed allocation")
    _write(PLAN,p)


def short_grade(c,s,modifier,observations=None):
    """No physical state touches the command path. Optional observations are from a previous training attempt."""
    start = process_time()
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    s["plant"].restore(a)
    A.restore_helpers(s["helpers"])
    a.model.geom_rgba[:] = s["color"]
    if observations is None:
        eye = A.roi.observer(rig,a.control_dt,False,wide)
        eye.base = deepcopy(s["vision"],{id(rig):rig})
        eye.camera.prior = deepcopy(s["camera"])
    player = deepcopy(s["pupil"])
    cut = s["cut"]
    t = cut["t"]
    x,q,ref,u,prev = [np.array(cut[k]) for k in ("x","q","ref","u","prev")]
    commands = []
    visible = []
    stopped = False
    for j in range(180):
        if j>=26 or observations is not None and j>=len(observations):
            stopped = True
        if not stopped and j:
            q = a.joints.copy()
            if observations is None:
                _,x,_,_,_ = eye.step(t+j,wide,q)
            else:
                packet = observations[j]
                assert packet["t"]==t+j
                x = None if packet["x"] is None else np.asarray(packet["x"])
            u = player.command(x,q,ref,stride,lo,hi)
        if not stopped:
            visible.append(None if x is None else x.tolist())
            stopped = x is not None and x[4]>.85
        if stopped:
            send = np.zeros_like(u)
        elif modifier is None:
            send = u
        else:
            send = modifier(None,x,q,ref,stride,lo,hi,u,prev)
        commands.append(send.tolist())
        _,_,end,cap,info = a.exchange(send,S.MP.FAR_COMMAND)
        ref = np.clip(ref+stride*send,lo,hi)
        prev = q
        if end or cap or any(e["kind"]=="legal_return" and e["side"]==1 for e in info["events"]):
            break
    offers = rally_outcomes(a.events)
    assert len(offers)==c["leg"]+1
    delivery = a.point_placements()["delivered"][c["leg"]]
    assert A.receipts.arrival(a.events,delivery)==c["arrival"]
    return dict(legal=offers[-1]["reward"],cpu=process_time()-start,commands=commands,observed=visible,
                events=digest_json(a.events),touch=bool(delivery["near_contact"]))


def benchmark(c):
    s = A.snapshot(c)
    base = _read(archive.dest(c,0))
    assert s["cut"]==base["cut"]
    old = _read(A.skill.MODEL)
    rows = []
    for k in MODES:
        target = _read(archive.dest(c,k))
        assert target["scorable"] and target["cut"]==base["cut"]
        d = dict(k=k,paid=target["target"]["legal"],full_cpu=target["cpu_s"])
        hit = target["placements"]["delivered"][c["leg"]]["near_contact"]
        contact = (hit["step"]-s["cut"]["t"]) if hit else None
        for role,observations in (("live",None),("cached",base["public_suffix"])):
            motor = archive.TimedMotor(s,archive.T.INTENTS[k],old) if k else None
            y = short_grade(c,s,motor,observations)
            n = min(len(y["observed"]),len(target["public_suffix"]))
            y["first_different_observation"] = next((j for j in range(n) if y["observed"][j]!=target["public_suffix"][j]["x"]),None)
            y["first_different_command"] = next((j for j,(a,b) in enumerate(zip(y["commands"],target["actual_suffix"])) if a!=b),None)
            y["exact_through_hit"] = (y["commands"][:contact]==target["actual_suffix"][:contact] if hit else None)
            d[role] = y
        rows.append(d)
    return dict(rows=rows,prefix=s["prefix_s"],id=c["id"],protocol=_hash(PLAN))


def run(part):
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p["pins"].items())
    S.C.worker([part])
    for c in p["cases"][part::3]:
        f = ROOT/f'case-{c["index"]:02}.json.gz'
        if f.exists():
            assert _read(f)["protocol"]==_hash(PLAN)
            continue
        with patch.object(S.M.C.core,"draw",A.DRAW), S.C.NEAR.local.partner.enabled([]):
            result = benchmark(c)
        _write(f,result)
        print(c["index"],[(r["paid"],r["live"]["legal"],r["cached"]["legal"]) for r in result["rows"]
                          if not r["paid"]==r["live"]["legal"]==r["cached"]["legal"]],
              [round(sum(r[k]["cpu"] for r in result["rows"]),2) for k in ("live","cached")],flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("stage",choices=("design","run"))
    ap.add_argument("--part",type=int,choices=range(3),default=0)
    args = ap.parse_args()
    design() if args.stage=="design" else run(args.part)
