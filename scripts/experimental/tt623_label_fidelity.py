"""Training-only fidelity of cheap nominal outcome labels for late motor memories."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt620_late_transfer as R
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

L = R.L
A,S = L.A,L.S
mentor = L.task.mentor
ROOT = Path("artifacts/tt623_label_fidelity")
PLAN = ROOT/"protocol.json"


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    cases = []
    files = [Path(__file__),Path(mentor.__file__),mentor.PLAN,mentor.BANK,L.BANK]
    for course in (L,R):
        files.extend([course.PLAN,course.ROOT/"summary.json"])
        for i,c in enumerate(course.check()["cases"]):
            f = course.ROOT/f"trial-{i:02}.json.gz"
            original = f if course is L else R.prior.ROOT/f"trial-{i:02}.json.gz"
            files.extend([f,original])
            cases.append(dict(c,receipt=str(f),original=str(original),pilot=course is L))
    plan = dict(cases=cases,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
                method="Can a training-only nominal teacher cheaply label alternative direct movements? "
                       "Restore the public tracking and encoder history on each of 55 original approaches. "
                       "At onset+10 score archived issued suffixes as a retrospective diagnostic only. "
                       "Separately, for each actually tried memory, issue its entire original demonstration "
                       "continuation to the nominal teacher instead of knowing what the pupil later did. "
                       "Compare to real five-tick intervention labels. No deployment or optimization.",
                gate="For endpoint-label training require at least 75% balanced accuracy on full demonstration "
                     "continuations, and at least 70% ordering by predicted loss within mixed-result TT619 "
                     "parents, averaged by parent, minimum 5 informative. Check true suffix ordering on the 14 "
                     "mean vs original flips separately, requiring 11/14 before using privileged suffix labels.")
    _write(PLAN,plan)


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p["pins"].items())
    return p


def goals(ref,actions,stride,lo,hi):
    track = []
    for u in actions[:21]:
        ref = np.clip(ref+stride*u,lo,hi)
        track.append(ref)
    return L.code.tail(np.asarray(track),21)


def evaluate(i,c,bank):
    start = process_time()
    receipt = _read(Path(c["receipt"]))
    old = _read(Path(c["original"]))
    src = A.grade_record(c["origin"],c["point"])
    if c["pilot"]:
        trials = receipt["roles"]
    else:
        trials = dict(original=old["roles"]["then"],mean=receipt["grade"])
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    a.launch(src["shot"],card=src["card"])
    a.partner.reset(seed=src["card"]["seed"])
    eye = A.roi.observer(rig,a.control_dt,False,wide)
    ref = np.array(_read(S.C.NEAR.source.PLAN)["ready"])
    coach = mentor.TEACHER
    coach.begin()
    t0 = receipt["cut"]["t"]
    with patch.object(S.M.C.core,"draw",A.DRAW), S.C.NEAR.local.partner.enabled([]):
        for t in range(t0+11):
            q = a.joints.copy()
            _,x,_,_,_ = eye.step(t,wide,q)
            coach.engine.observe(t,eye.base.eye,q,ref.copy())
            if t==t0+10:
                break
            u = np.asarray(src["actions"][t])
            if t>=t0:
                assert u.tolist()==trials["mean"]["commands"][t-t0]
            _,_,done,cap,_ = a.exchange(u,S.MP.FAR_COMMAND)
            assert not done and not cap
            ref = np.clip(ref+stride*u,lo,hi)
    assert x.tolist()==trials["mean"]["observed"][10]
    ids,short = bank.read(x,q,ref)
    assert ids==(trials["mean"]["ids"] if c["pilot"] else receipt["ids"])
    rows = list(coach.priors.rows)+list(coach.priors.online)
    full = np.array([rows[k][1] for k in ids])
    np.testing.assert_array_equal(short,full[:,:5,:5])
    # Preserve the original gripper setting for each nominal option.
    full[:,:,5] = ref[5]
    choices = dict(zip(L.ROLES[:3],full,strict=True))
    choices["mean"] = full.mean(0)
    commands = {r:goals(ref,v["commands"][10:],stride,lo,hi) for r,v in trials.items()}
    assert coach.engine.sync()
    pre = process_time()
    names = list(commands)+["demo-"+r for r in trials if r!="original"]
    tapes = list(commands.values())+[choices[r] for r in trials if r!="original"]
    loss,legal,_,_,_ = coach.trial(tapes,long=True)
    assert np.isfinite(loss).all()
    pred = {k:dict(loss=float(l),legal=bool(y)) for k,l,y in zip(names,loss,legal,strict=True)}
    return dict(i=i,protocol=_hash(PLAN),labels={k:bool(v["legal"]) for k,v in trials.items()},
                ids=ids,pred=pred,packet=digest_json([x.tolist(),q.tolist(),ref.tolist()]),
                batch_s=process_time()-pre,cpu=process_time()-start)


def run(part):
    p = check()
    with np.load(L.BANK) as data:
        bank = L.Library(data)
    with S.C.speed.fast_court():
        mentor.worker([part],"teacher")
        for i in range(part,len(p["cases"]),3):
            f = ROOT/f"trial-{i:02}.json"
            if not f.exists():
                _write(f,evaluate(i,p["cases"][i],bank))
            z = _read(f)
            assert z["protocol"]==_hash(PLAN)
            print(i,round(z["batch_s"],4),round(z["cpu"],2),flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2"])
    v = ap.parse_args().mode
    design() if v=="design" else run(int(v))
