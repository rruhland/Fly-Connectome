"""Collect physically coordinated teacher alternatives after five actual pupil commands."""
from argparse import ArgumentParser
from collections import deque
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt627_delayed_teacher as history
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

D = history.D
A,S,mentor = D.A,D.S,D.mentor
ROOT = Path("artifacts/tt628_coordinated_sets")
PLAN = ROOT/"protocol.json"
OFFSET = 5
N = 15


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    history.check()
    past = history.ROOT/"summary.json"
    assert _read(past)["early_help"]
    p = D.check()
    paths = [Path(__file__),Path(D.__file__),D.PLAN,history.PLAN,past,Path(A.__file__),
             Path(mentor.__file__),mentor.BANK,Path(D.nominal.L.code.__file__)]
    out = dict(groups=p["groups"],held=p["held"],pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        method="Same 59 TT626 approaches. Begin the teaching window five ticks earlier, avoiding late isolated "
               "pulses. Supply the actual public history. Collect each distinct nominally legal full trajectory "
               "tested by the frozen teacher search at +5. Translate to attainable joint references at ticks 5–19. "
               "Add the true earlier pupil trajectory only when paid. Training-only set supervision. "
               "Do not alter the held assignments. No pupil predictions depend on nominal state.",
        gate="Require at least 15 of 22 misses to have an accepted teacher motion, including ten with more than "
             "one option. Fit one direct joint readout with compatible targets across releases vs a single target "
             "fit. Physical test must rescue 4/8 and lose <=1/8 while beating single targets by 2 net to advance.")
    _write(PLAN,out)


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    D.check()
    return p


def attainable(path,ref,stride,lo,hi):
    states = []
    for r in path[:N]:
        ref = np.clip(ref+stride*np.clip((np.clip(r,lo,hi)-ref)/stride,-.8,.8),lo,hi)
        states.append(ref[:5].tolist())
    assert len(states)==N
    return states


def options(coach,t,eye,x,q,ref,clock,pre,stride,lo,hi):
    coach.best = None
    coach.tick = -99
    coach.next = 0
    coach.samples = deque(pre,maxlen=7)
    raw = clock.observed.base(x,q)
    trial = coach.trial
    examples = {}
    n = 0
    def readout(goals,*,long=False,traces=False):
        nonlocal n
        result = trial(goals,long=long,traces=traces)
        if long and not getattr(coach,"in_rank",False):
            n += len(goals)
            for path,loss,ok in zip(goals,result[0],result[1],strict=True):
                if ok:
                    y = attainable(path,ref,stride,lo,hi)
                    key = digest_json(y)
                    if key not in examples or examples[key]["cost"]>loss:
                        examples[key] = dict(path=y,cost=float(loss))
        return result
    count = len(coach.notes)
    with patch.object(coach,"trial",readout):
        coach.step(t,eye.base.eye,x,q,ref,raw)
    return list(examples.values()),n,coach.notes[count:]


def collect(cases,src):
    start = process_time()
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    a.launch(src["shot"],card=src["card"])
    a.partner.reset(seed=src["card"]["seed"])
    coach = mentor.TEACHER
    before = coach.priors.digest()
    coach.begin()
    coach.serial = mentor.SERIAL+src["card"]["index"]
    eye = A.roi.observer(rig,a.control_dt,False,wide)
    ref = np.array(_read(S.C.NEAR.source.PLAN)["ready"])
    student = A.skill.P.Player("learned")
    clock = A.phase_player()
    rows = []
    onset = None
    with patch.object(S.M.C.core,"draw",A.DRAW), S.C.NEAR.local.partner.enabled([]):
        for t,sent in enumerate(src["actions"]):
            c = cases[len(rows)]
            q = a.joints.copy()
            _,x,_,_,_ = eye.step(t,wide,q)
            pre = tuple(clock.prior.samples)
            u = student.command(x,q,ref,stride,lo,hi)
            clock.command(x,q,ref,stride,lo,hi)
            assert u.tolist()==sent,(c["id"],t)
            if onset is None and c["early"]<=t<c["late"] and x is not None and x[4]<-.85 and clock.prior.age==0:
                onset = t
            if onset is not None and t==onset+OFFSET:
                assert x is not None and x[4]<-.85
                choices,n,notes = options(coach,t,eye,x,q,ref,clock,pre,stride,lo,hi)
                real = D.nominal.goals(ref,np.array(src["actions"][t:]),stride,lo,hi)[:N,:5]
                rows.append(dict(case=c,t=t,x=x.tolist(),q=q.tolist(),ref=ref.tolist(),prev=prev.tolist(),
                                 u=sent,prefix=digest_json(src["actions"][:t]),choices=choices,real=real.tolist(),
                                 candidates=n,notes=notes))
                onset = None
                if len(rows)==len(cases):
                    break
            else:
                coach.engine.observe(t,eye.base.eye,q,ref.copy())
            if t>=c["late"]:
                raise ValueError(f"Missing public onset {c['id']}")
            _,_,done,cap,_ = a.exchange(u,S.MP.FAR_COMMAND)
            assert not (done or cap)
            ref = np.clip(ref+stride*u,lo,hi)
            prev = q
    assert len(rows)==len(cases) and coach.priors.digest()==before
    return rows,process_time()-start


def run(part):
    p = check()
    with S.C.speed.fast_court():
        mentor.worker([part],"teacher")
        for i in range(part,len(p["groups"]),4):
            f = ROOT/f"set-{i:02}.json.gz"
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
            print(i,[(r["case"]["paid"],len(r["choices"])) for r in z["rows"]],round(z["cpu"],2),flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2","3"])
    v = ap.parse_args().mode
    design() if v=="design" else run(int(v))
