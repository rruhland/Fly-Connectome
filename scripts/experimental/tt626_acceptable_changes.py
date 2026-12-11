"""Collect sets of acceptable local changes to the direct pupil on its own trajectories.

Training labels only. The optical teacher receives commanded goals and its own
sensor history. The true later pupil tape is a retrospective training baseline.
"""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt623_label_fidelity as nominal
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

A,S,mentor = nominal.A,nominal.S,nominal.mentor
ROOT = Path("artifacts/tt626_acceptable_changes")
PLAN = ROOT/"protocol.json"
SEED = 6263019
RADIUS = .48
DURATION = 3
DELAY = 10
GAINS = (.75,1.,1.25)


def changes():
    rng = np.random.default_rng(SEED)
    pairs = rng.normal(size=(11,5))
    half = np.vstack([np.eye(5),pairs/np.linalg.norm(pairs,axis=1,keepdims=True)])
    return RADIUS*np.vstack([np.zeros((1,5)),half,-half])


def inputs(path):
    z = _read(path)
    assert z["complete"] and not z.get("censored")
    start = z["points"][0]["card"]["id"]
    cases = []
    for j,pt in enumerate(z["points"]):
        offers = rally_outcomes(pt["events"])
        for k,d in enumerate(pt["placements"]["delivered"]):
            if k>=len(offers) or k>=8:
                continue
            y = offers[k]
            end = d["near_contact"] or pt["terminal"]
            assert y["reward"] is not None and d["far_contact"] and d["near_bounce"]
            cases.append(dict(parent=start,id=pt["card"]["id"],origin=str(path),point=j,leg=k,
                width=pt["card"]["exposure"],early=d["far_contact"]["step"],late=end["step"],
                arrival=A.receipts.arrival(pt["events"],d),paid=bool(y["legal"])))
    return cases


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = nominal.check()
    earlier = {c["id"] for c in p["cases"]}
    fit = sorted(Path("artifacts/tt568_full_streaks").glob("fresh-*-tt553.json.gz"))
    test = sorted(Path("artifacts/tt565_committed_course").glob("train-*-tt553.json.gz"))
    assert len(fit)==len(test)==24
    groups = []
    for f in fit:
        allrows = inputs(f)
        selected = [r for r in allrows if r["paid"]][:2]+[r for r in allrows if not r["paid"]]
        assert selected and all(r["id"] not in earlier for r in selected)
        groups.append(selected)
    used = earlier | {r["id"] for group in groups for r in group}
    pool = [r for f in test for r in inputs(f) if r["id"] not in used]
    held = []
    parents = set()
    for ok in (False,True):
        for width in ("compact","lateral"):
            eligible = [r for r in pool if r["paid"]==ok and r["width"]==width]
            placed = []
            for r in sorted(eligible,key=lambda v:(v["late"],v["id"])):
                if r["parent"] not in parents:
                    parents.add(r["parent"])
                    placed.append(r)
                if len(placed)==4:
                    break
            assert len(placed)==4
            held += placed
    files = [Path(__file__),Path(nominal.__file__),nominal.PLAN,Path(mentor.__file__),
             mentor.PLAN,mentor.BANK,Path(A.__file__),*fit,*test]
    out = dict(groups=groups,held=held,actions=changes().tolist(),gains=GAINS,seed=SEED,
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        design="Training only. Up to first two paid offers per TT568 game plus faults on first eight offers "
               "of each point. Reserve 16 other TT565 groups, four per paid status and exposure. "
               "At public onset plus ten, add a fixed signed five-joint rate change for three controls. "
               "Use the pupil's actual signed suffix elsewhere during training. 32 directions at three "
               "amplitudes plus untouched. Keep a nonzero direction only if legal under all three doses. "
               "Retain zero as acceptable for every real success, never for a real failure.",
        gate="Need robust choices on >=60% of original misses and at least three such choices on >=40%. "
             "If passed, jointly fit a low-capacity direct feedback law to accepted sets. Compare against "
             "same law fitted to single independent choices. No label for an empty set. Require 4/8 physical "
             "held repairs, at most 1 prior loss, net at least two better than single-label, then recheck next "
             "returns. No play certification. Real play must compute every command from live observations.")
    _write(PLAN,out)
    print(len(groups),sum(map(len,groups)),len(held),flush=True)


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def templates(ref,suffix,stride,lo,hi):
    steps = changes()[1:]
    offsets = np.vstack([np.zeros(5),*(g*steps for g in GAINS)])
    out = np.broadcast_to(suffix[:21],(len(offsets),min(21,len(suffix)),6)).copy()
    out[:,:DURATION,:5] = np.clip(out[:,:DURATION,:5]+offsets[:,None,:],-.8,.8)
    pos = []
    for rates in out.transpose(1,0,2):
        ref = np.clip(ref+rates*stride,lo,hi)
        pos.append(ref)
    while len(pos)<21:
        pos.append(ref)
    return np.stack(pos,axis=1)


def grade(coach,ref,suffix,stride,lo,hi):
    targets = templates(ref,suffix,stride,lo,hi)
    assert coach.engine.sync()
    coach.in_rank,coach.metrics,coach.decision_tick = False,{},coach.engine.tick
    start = process_time()
    loss,legal,_,_,_ = coach.trial(targets,long=True)
    assert np.isfinite(loss).all()
    robust = np.flatnonzero(legal[1:].reshape(len(GAINS),-1).all(0))+1
    return dict(loss=loss.tolist(),legal=legal.tolist(),robust=robust.tolist(),batch=process_time()-start)


def collect(cases,src):
    start = process_time()
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    a.launch(src["shot"],card=src["card"])
    a.partner.reset(seed=src["card"]["seed"])
    coach = mentor.TEACHER
    coach.begin()
    eye = A.roi.observer(rig,a.control_dt,False,wide)
    ref = np.array(_read(S.C.NEAR.source.PLAN)["ready"])
    player = A.skill.P.Player("learned")
    clock = A.phase_player()
    rows = []
    onset = None
    with patch.object(S.M.C.core,"draw",A.DRAW), S.C.NEAR.local.partner.enabled([]):
        for t,sent in enumerate(src["actions"]):
            c = cases[len(rows)]
            q = a.joints.copy()
            _,x,_,_,_ = eye.step(t,wide,q)
            coach.engine.observe(t,eye.base.eye,q,ref.copy())
            u = player.command(x,q,ref,stride,lo,hi)
            clock.command(x,q,ref,stride,lo,hi)
            assert u.tolist()==sent,(c["id"],t)
            if onset is None and c["early"]<=t<c["late"] and x is not None and x[4]<-.85 and clock.prior.age==0:
                onset = t
            if onset is not None and t==onset+DELAY:
                assert x is not None and x[4]<-.85 and t<c["late"], (c["id"],t,c["late"])
                outcome = grade(coach,ref,np.array(src["actions"][t:]),stride,lo,hi)
                rows.append(dict(case=c,t=t,x=x.tolist(),q=q.tolist(),ref=ref.tolist(),prev=prev.tolist(),
                                 u=sent,prefix=digest_json(src["actions"][:t]),**outcome))
                onset = None
                if len(rows)==len(cases):
                    break
            if t>=c["late"]:
                raise ValueError(f"Missing public onset {c['id']}")
            _,_,done,cap,_ = a.exchange(u,S.MP.FAR_COMMAND)
            assert not (done or cap)
            ref = np.clip(ref+stride*u,lo,hi)
            prev = q
    assert len(rows)==len(cases)
    return rows,process_time()-start


def run(part):
    p = check()
    with S.C.speed.fast_court():
        mentor.worker([part],"teacher")
        for i in range(part,len(p["groups"]),4):
            f = ROOT/f"course-{i:02}.json.gz"
            if not f.exists():
                g = p["groups"][i]
                rows = []
                cpu = 0.
                for j in sorted(set(c["point"] for c in g)):
                    cases = [c for c in g if c["point"]==j]
                    r,dt = collect(cases,A.grade_record(cases[0]["origin"],j))
                    rows.extend(r)
                    cpu += dt
                _write(f,dict(i=i,protocol=_hash(PLAN),rows=rows,cpu=cpu))
            z = _read(f)
            assert z["protocol"]==_hash(PLAN)
            print(i,[(r["case"]["paid"],len(r["robust"])) for r in z["rows"]],round(z["cpu"],2),flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2","3"])
    v = ap.parse_args().mode
    design() if v=="design" else run(int(v))
