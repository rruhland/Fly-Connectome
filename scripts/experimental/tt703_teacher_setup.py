"""On the same incoming ball and request seed, does one teacher stroke help the next pupil stroke?"""
from collections import deque
from copy import deepcopy
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np

from . import tt634_preparation as H, tt582_downstream_practice as N
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

A,S,mentor = H.A,H.S,H.mentor
ROOT = Path("artifacts/tt703_teacher_setup")
PLAN = ROOT/"protocol.json"


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    cases = N.check()["cases"]
    assert len(cases)==len(set(c["parent_id"] for c in cases))==32
    files = [Path(__file__),Path(H.__file__),Path(N.__file__),Path(A.__file__),Path(mentor.__file__),
             Path(A.skill.P.__file__),mentor.BANK,mentor.PLAN,N.PLAN,
             *[Path(c["origin"]) for c in cases],*[N.file(c,"stock",j) for c in cases for j in range(4)]]
    _write(PLAN,dict(cases=cases,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Recreate the 32 TT582 chosen paid approaches. Use frozen TT476 on the historical "
        "arm from the public TT553 cue for up to 20 ticks, handing back at visible outbound motion "
        "if earlier. Reuse those commands only at that identical physical source under four TT478 "
        "reply draws. Compare the archived TT553 stroke with its identical draw seed. TT553 watches "
        "throughout and issues all commands on the next offer. Stop at next award or natural end. "
        "Record every loss and no-offer separately. Check current incoming fingerprint, prefix, "
        "contact invariance across draws and TT553 parity on draw zero. Scores are conditional on "
        "the selected paid stock approach. 22/128 historical pupil follow-ups failed. This measures "
        "the causal effect of changing the whole first stroke including the recovery it induces. "
        "No online claims or fresh qualification.",
        gate="Prioritize changing the previous stroke if setup produces at least 10 net additional "
        "next legal returns across all 128 branches, no more than one lost current root, at least "
        "six more improved than worsened roots and at least 99% opponent replies to legal current "
        "shots. Otherwise compare the effect of coaching the next stroke itself. Group by root."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def teach(c,old):
    start = process_time()
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    card = old["card"]
    a.launch(old["shot"],card=card)
    a.partner.reset(seed=card["seed"])
    eye = A.roi.observer(rig,a.control_dt,False,wide)
    student,clock = A.skill.P.Player("learned"),A.phase_player()
    ref = np.array(_read(S.C.NEAR.source.PLAN)["ready"])
    prev = a.joints.copy()
    coach = mentor.TEACHER
    coach.begin()
    coach.serial = mentor.SERIAL+card["index"]
    before = coach.priors.digest()
    s,commands = None,[]
    for t in range(c["late"]+21):
        q = a.joints.copy()
        _,x,_,_,_ = eye.step(t,wide,q)
        pre = tuple(clock.prior.samples)
        u = student.command(x,q,ref,stride,lo,hi)
        clock.command(x,q,ref,stride,lo,hi)
        if s is None and c["early"]<=t<c["late"] and x is not None and x[4]<-.85 and clock.prior.age==0:
            cut = dict(t=t,x=x.tolist(),q=q.tolist(),ref=ref.tolist(),u=u.tolist(),prev=prev.tolist(),
                       feature=A.public_feature(x,q,ref,u,prev).tolist(),prefix=digest_json(old["actions"][:t]))
            s = dict(plant=A.State(a),helpers=A.freeze_helpers(),camera=deepcopy(eye.camera.prior),
                     vision=deepcopy(eye.base,{id(rig):rig}),pupil=deepcopy(student),color=a.model.geom_rgba.copy(),
                     cut=cut)
            coach.samples = deque(pre,maxlen=7)
        if s is None:
            coach.engine.observe(t,eye.base.eye,q,ref.copy())
            u = np.array(old["actions"][t])
        else:
            if x is not None and x[4]>.85:
                break
            target = coach.step(t,eye.base.eye,x,q,ref,clock.observed.base(x,q))
            u = np.clip((np.clip(target,lo,hi)-ref)/stride,-.8,.8)
            commands.append(u.tolist())
            if len(commands)==20:
                break
        _,_,done,cap,_ = a.exchange(u,S.MP.FAR_COMMAND)
        assert not cap
        if done:
            break
        prev = q
        ref = np.clip(ref+stride*u,lo,hi)
    assert s and commands and coach.priors.digest()==before
    return s,commands,process_time()-start


class Tape:
    def __init__(self,commands):
        self.commands = iter(commands)

    def __call__(self,unused,x,q,ref,stride,lo,hi,u,prev):
        return np.asarray(next(self.commands,u))


def file(c,j):
    return ROOT/f'branch-{c["index"]:02}-{j}.json.gz'


def run(part):
    p = check()
    with S.C.speed.fast_court():
        mentor.worker([part],"teacher")
        for c in p["cases"][part::4]:
            i = c["index"]
            if all(file(c,j).exists() for j in range(4)):
                continue
            with patch.object(S.M.C.core,"draw",A.DRAW), S.C.NEAR.local.partner.enabled([]), patch.object(N,"HORIZON",1):
                old = A.grade_record(c["origin"],c["point"])
                s,commands,cpu = teach(c,old)
                prior = _read(N.file(c,"stock",0))
                assert s["cut"]==prior["cut"]
                base = N.branch(c,"stock",c["futures"][0],s)
                assert base["actual_suffix"]==prior["actual_suffix"][:len(base["actual_suffix"])]
                assert base["events"]==prior["events"][:len(base["events"])]
                assert base["target"]==prior["target"]
                _write(ROOT/f"prefix-{i:02}.json",dict(cut=s["cut"],commands=commands,cpu=cpu,
                    parity=base["cpu_s"],events=digest_json(base["events"]),protocol=_hash(PLAN)))
                for j,seed in enumerate(c["futures"]):
                    if file(c,j).exists():
                        assert _read(file(c,j))["protocol"]==_hash(PLAN)
                        continue
                    with patch.object(N.T,"Motor",lambda *args:Tape(commands)):
                        v = N.branch(c,"coach",seed,s)
                    assert not v["unresolved"] and v["target"]["incoming"]==c["arrival"]
                    assert v["actual_suffix"][:len(commands)]==commands
                    _write(file(c,j),dict(v,protocol=_hash(PLAN)))
                    print(i,j,v["target"]["legal"],v["target"]["next_legal"],round(v["cpu_s"],2),flush=True)


if __name__=="__main__":
    design() if sys.argv[1]=="design" else run(int(sys.argv[1]))
