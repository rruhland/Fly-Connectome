"""Can a single late teacher decision fix repeated errors on the student's actual path?"""
from argparse import ArgumentParser
from collections import deque
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt615_fresh_transfer as fresh, tt616_retained_shots as prior
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

T = fresh.T
A = T.A
S = A.S
mentor = A.skill.MENTOR
ROOT = Path("artifacts/tt618_teaching_window")
PLAN = ROOT/"protocol.json"
ROLES = {"late":(10,15),"early":(0,5),"whole":(0,20)}


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    fresh.check()
    summary = fresh.ROOT/"summary.json"
    a = _read(summary)["results"]["carry"]
    faults = [i for i,n in enumerate(a["scores"]) if not n]
    assert len(faults)==6
    indices = list(faults)
    for i in faults:
        indices.append(min((j for j in range(24) if j not in indices and j%2==i%2),key=lambda j:(abs(i-j),j)))
    cases = []
    files = [Path(__file__),fresh.PLAN,summary,Path(mentor.__file__),mentor.BANK,mentor.PLAN]
    for i in indices:
        f = fresh.path("carry",i)
        files.append(f)
        c = T.forecast.archive.records(f,"carry")[0]
        assert c["point"]==c["leg"]==0
        cases.append(dict(c,index=i,paid=a["scores"][i]>0))
    p = dict(cases=cases,windows=ROLES,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
             pilot="Development only. All six TT615 carried opening failures and nearest unused paid start "
                   "of the same exposure by assignment index. Freeze learner at its actual opening memory. "
                   "During the selected window let a training-only TT476 mentor supply the entire signed "
                   "movement while the pupil observes the actual trajectory. Then give control back. "
                   "No additional queries after the window. Recheck native arrival and original approach.",
             gate="A single teaching window must repair at least 4 of 6 with no loss of six paid controls. "
                  "If neither does, require at least 5 repairs and at most 1 loss from whole-stroke teaching "
                  "to pursue a longer training correction. Otherwise stop this intervention.")
    _write(PLAN,p)
    print(indices)


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==h for k,h in p["pins"].items())
    fresh.check()
    return p


def trial(c,role,model):
    z = _read(Path(c["origin"]))
    old = z["points"][0]
    card,shot = old["card"],old["shot"]
    onset = old["credit"][0]["onset"]
    begin,end = ROLES[role]
    start = process_time()
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    a.launch(shot,card=card)
    a.partner.reset(seed=card["seed"])
    eye = A.roi.observer(rig,a.control_dt,False,wide)
    student = T.Player(model,T.Memory("frozen",z["start"]))
    ref = np.array(_read(S.C.NEAR.source.PLAN)["ready"])
    coach = mentor.TEACHER
    before = coach.priors.digest()
    coach.begin()
    coach.serial = mentor.SERIAL+card["index"]
    cmds,examples,calls = [],[],[]
    original = coach.search
    def logged(t,*args,**kw):
        calls.append(t-onset)
        return original(t,*args,**kw)
    with (patch.object(S.M.C.core,"draw",A.DRAW),S.C.NEAR.local.partner.enabled([]),
          patch.object(coach,"search",logged)):
        for t in range(onset+180):
            q = a.joints.copy()
            _,x,_,_,_ = eye.step(t,wide,q)
            pre = tuple(student.clock.prior.samples)
            u = student.command(x,q,ref,stride,lo,hi)
            j = t-onset
            if j<begin:
                assert u.tolist()==old["actions"][t], (c["id"],role,j)
                coach.engine.observe(t,eye.base.eye,q,ref.copy())
            elif j<end:
                if j==begin:
                    coach.samples = deque(pre,maxlen=7)
                base = student.clock.observed.base(x,q)
                d = coach.step(t,eye.base.eye,x,q,ref,base)
                v = np.clip((np.clip(d,lo,hi)-ref)/stride,-.8,.8)
                examples.append(dict(j=j,x=None if x is None else x.tolist(),q=q.tolist(),
                                     ref=ref.tolist(),student=u.tolist(),issued=v.tolist()))
                u = v
            cmds.append(u.tolist())
            _,_,done,cap,info = a.exchange(u,S.MP.FAR_COMMAND)
            ref = np.clip(ref+stride*u,lo,hi)
            if cap:
                raise ValueError("Unsettled point")
            student.hear([int(v["side"]) for v in info["events"] if v["kind"]=="legal_return"])
            if done or student.updates:
                break
        else:
            raise ValueError("Unsettled offer")
    assert coach.priors.digest()==before
    assert student.windows[0]["t"]==onset
    assert all(begin<=v<end for v in calls) and len(calls)<=(end-begin)//5
    row = dict(events=list(a.events),placements=a.point_placements())
    delivery = row["placements"]["delivered"][0]
    incoming = A.receipts.arrival(row["events"],delivery)
    assert incoming==c["arrival"]
    credit = rally_outcomes(row["events"])
    assert len(credit)==1 and credit[0]["reward"] is not None
    return S.C.servo.util.normalize(dict(row,protocol=_hash(PLAN),id=c["id"],role=role,calls=calls,
        onset=onset,earned=credit[0]["legal"],actions=cmds,examples=examples,notes=coach.notes,
        prefix=digest_json(cmds[:onset+begin]),cpu=process_time()-start))


def run(part):
    p = check()
    with np.load(T.forecast.MODEL) as data:
        model = T.forecast.Forecast(data)
    with S.C.speed.fast_court():
        mentor.worker([part],"teacher")
        for i in range(part,len(p["cases"]),3):
            c = p["cases"][i]
            for role in ROLES:
                f = ROOT/f'{i:02}-{role}.json.gz'
                if not f.exists():
                    _write(f,trial(c,role,model))
                r = _read(f)
                assert r["protocol"]==_hash(PLAN)
                print(i,c["id"],role,r["earned"],r["calls"],round(r["cpu"],2),flush=True)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("mode",choices=["design","0","1","2"])
    arg = parser.parse_args().mode
    design() if arg=="design" else run(int(arg))
