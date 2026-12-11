"""Can the teacher still correct faults outside the late three-command action family?"""
from argparse import ArgumentParser
from collections import deque
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import tt626_report as training
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

D = training.T
A,S,mentor = D.A,D.S,D.mentor
ROOT = Path("artifacts/tt627_delayed_teacher")
PLAN = ROOT/"protocol.json"
ROLES = {"late":10,"whole":0}


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = D.check()
    files = [D.PLAN,D.ROOT/"summary.json",Path(__file__),Path(D.__file__),Path(mentor.__file__)]
    cases = []
    for f,z in training.records(p):
        files.append(f)
        for row in z["rows"]:
            if not row["case"]["paid"] and not row["robust"]:
                cases.append(dict(row["case"],onset=row["t"]-D.DELAY,packet=row["x"]))
    assert len(cases)==9
    out = dict(cases=cases,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
               method="All nine misses unsolved by any TT626 direction at all three strengths. Training-only "
                      "TT476 takes over from the same public cue, or ten ticks later, until cue+20. "
                      "The original learner keeps observing its actual path. Hand back for the following offer. "
                      "No retraining on the test cases, no other intervention or redraw.",
               decision="If delayed guidance saves at least six the small movement family is too restrictive. "
                        "If full guidance saves at least six and beats delayed by at least three, prioritize "
                        "continuous coordinated preparation. If neither, check which faults defeated even full "
                        "guidance before considering a different training contract.")
    _write(PLAN,out)


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    D.check()
    return p


def run_trial(c,role):
    old = A.grade_record(c["origin"],c["point"])
    card,shot = old["card"],old["shot"]
    begin = ROLES[role]
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    start = process_time()
    a.launch(shot,card=card)
    a.partner.reset(seed=card["seed"])
    eye = A.roi.observer(rig,a.control_dt,False,wide)
    student = A.skill.P.Player("learned")
    clock = A.phase_player()
    ref = np.asarray(_read(S.C.NEAR.source.PLAN)["ready"])
    coach = mentor.TEACHER
    before = coach.priors.digest()
    coach.begin()
    coach.serial = mentor.SERIAL+card["index"]
    actions,logs,calls = [],[],[]
    search = coach.search
    def logged(t,*args,**kwargs):
        calls.append(t-c["onset"])
        return search(t,*args,**kwargs)
    onset = None
    near,far = 0,0
    with (patch.object(S.M.C.core,"draw",A.DRAW), S.C.NEAR.local.partner.enabled([]),
          patch.object(coach,"search",logged)):
        for t in range(c["onset"]+300):
            q = a.joints.copy()
            _,x,_,_,_ = eye.step(t,wide,q)
            pre = tuple(clock.prior.samples)
            u = student.command(x,q,ref,stride,lo,hi)
            clock.command(x,q,ref,stride,lo,hi)
            if onset is None and c["early"]<=t<c["late"] and x is not None and x[4]<-.85 and clock.prior.age==0:
                onset = t
                assert onset==c["onset"]
            j = t-onset if onset is not None else -1
            if j<begin:
                assert u.tolist()==old["actions"][t]
                coach.engine.observe(t,eye.base.eye,q,ref.copy())
            elif j<20:
                if j==begin:
                    if role=="late":
                        assert x.tolist()==c["packet"]
                    coach.samples = deque(pre,maxlen=7)
                raw = clock.observed.base(x,q)
                wanted = coach.step(t,eye.base.eye,x,q,ref,raw)
                v = np.clip((np.clip(wanted,lo,hi)-ref)/stride,-.8,.8)
                logs.append(dict(j=j,q=q.tolist(),ref=ref.tolist(),x=None if x is None else x.tolist(),
                                 student=u.tolist(),issued=v.tolist()))
                u = v
            actions.append(u.tolist())
            _,_,done,cap,info = a.exchange(u,S.MP.FAR_COMMAND)
            ref = np.clip(ref+stride*u,lo,hi)
            assert not cap
            for e in info["events"]:
                if e["kind"]=="legal_return":
                    if e["side"]==-1:
                        far += 1
                    elif far:
                        near += 1
            if done or near>=c["leg"]+2:
                break
        else:
            raise ValueError("Unsettled continuation")
    assert coach.priors.digest()==before and onset is not None
    row = dict(events=list(a.events),placements=a.point_placements())
    target = A.receipts.pair_result(row,c["leg"])
    assert target and target["incoming"]==c["arrival"]
    return S.C.servo.util.normalize(dict(row,id=c["id"],role=role,target=target,actual_suffix=actions[onset:],
        cut=dict(t=onset,prefix=digest_json(actions[:onset])),protocol=_hash(PLAN),
        logs=logs,calls=calls,notes=coach.notes,cpu=process_time()-start))


def run(part):
    p = check()
    with S.C.speed.fast_court():
        mentor.worker([part],"teacher")
        for c in p["cases"][part::3]:
            for role in ROLES:
                f = ROOT/f'{c["id"]}-{role}.json.gz'
                if not f.exists():
                    _write(f,run_trial(c,role))
                r = _read(f)
                assert r["protocol"]==_hash(PLAN)
                print(c["id"],role,r["target"]["legal"],r["target"]["next_legal"],r["calls"],flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2"])
    arg = ap.parse_args().mode
    design() if arg=="design" else run(int(arg))
