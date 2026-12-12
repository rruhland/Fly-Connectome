"""Paired native practice. Credit an early movement across several real controllers."""
from argparse import ArgumentParser
from collections import deque
from copy import deepcopy
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import (tt633_crossover as earlier, tt610_fast_practice as fast, tt612_overlap as forecast,
               tt619_late_memory as recall)
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

T = earlier.T
S,A,mentor = T.S,T.A,T.mentor
ROOT = Path("artifacts/tt634_preparation")
PLAN = ROOT/"protocol.json"
PREP = ("stock","guide")
FINISH = ("base","overlap","memory")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    earlier.check()
    p = T.D.check()
    source = earlier.ROOT/"summary.json"
    assert _read(source)["decision"]=="prep"
    cases = sum(p["groups"],[])
    paths = [Path(__file__),Path(A.__file__),Path(mentor.__file__),Path(fast.__file__),Path(recall.__file__),
             Path(forecast.__file__),forecast.MODEL,recall.BANK,source,T.D.PLAN,earlier.PLAN]
    _write(PLAN,dict(cases=cases,held=p["held"],pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        method="All TT626 practice arrivals. On an identical physical and optical prefix, issue either TT553 or "
               "the first ten controls of TT476. Cross with TT553, a TT612 overlapping finish initialized at +10, "
               "and a five-tick TT619 mean finish returning to TT553. Score by live TT610 short practice only. "
               "Credit a demonstrated prefix on strict net gain in actual direct completion. Keep stock on ties. "
               "Track individually both lost protections and gains. Never feed that comparison to live control.",
        gate="Proceed to learning if guide wins at least eight arrivals, including at least six old faults, "
             "and stock followed by base reproduces all 59 historical labels. Compare paired learning with "
             "training from the base finish only and using the guide indiscriminately. Test the same 16 separate "
             "TT565 approaches as TT629, demand >=4/8 rescued, <=1/8 lost, and no fewer following returns "
             "than stock. Require an advantage over both controls to attribute a gain to paired multi-finish credit."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==h for k,h in p["pins"].items())
    T.D.check()
    return p


def prepare(c,old):
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    card = old["card"]
    a.launch(old["shot"],card=card)
    a.partner.reset(seed=card["seed"])
    eye = A.roi.observer(rig,a.control_dt,False,wide)
    student,clock = A.skill.P.Player("learned"),A.phase_player()
    ref = np.asarray(_read(S.C.NEAR.source.PLAN)["ready"])
    coach = mentor.TEACHER
    coach.begin()
    coach.serial = mentor.SERIAL+card["index"]
    before = coach.priors.digest()
    s = None
    commands = []
    for t in range(c["late"]+10):
        q = a.joints.copy()
        _,x,_,_,_ = eye.step(t,wide,q)
        pre = tuple(clock.prior.samples)
        u = student.command(x,q,ref,stride,lo,hi)
        clock.command(x,q,ref,stride,lo,hi)
        if s is None:
            assert old["actions"][t]==u.tolist()
            if c["early"]<=t<c["late"] and x is not None and x[4]<-.85 and clock.prior.age==0:
                cut = dict(t=t,x=x.tolist(),q=q.tolist(),ref=ref.tolist(),u=u.tolist(),prev=prev.tolist(),
                           prefix=digest_json(old["actions"][:t]))
                s = dict(plant=A.State(a),helpers=A.freeze_helpers(),camera=deepcopy(eye.camera.prior),
                         vision=deepcopy(eye.base,{id(rig):rig}),pupil=deepcopy(student),color=a.model.geom_rgba.copy(),
                         cut=cut)
                coach.samples = deque(pre,maxlen=7)
        if s is None:
            coach.engine.observe(t,eye.base.eye,q,ref.copy())
        else:
            target = coach.step(t,eye.base.eye,x,q,ref,clock.observed.base(x,q))
            u = np.clip((np.clip(target,lo,hi)-ref)/stride,-.8,.8)
            commands.append(u.tolist())
            if len(commands)==10:
                break
        _,_,done,cap,_ = a.exchange(u,S.MP.FAR_COMMAND)
        assert not cap and not done
        prev = q
        ref = np.clip(ref+stride*u,lo,hi)
    assert s and len(commands)==10 and coach.priors.digest()==before
    return s,commands,deepcopy(coach.notes)


class Intervention:
    def __init__(self,commands,role,model,bank):
        self.commands = commands
        self.role = role
        self.bank = bank
        self.t = -1
        self.overlap = forecast.Control(model,True)
        self.y = None

    def __call__(self,unused,x,q,ref,stride,lo,hi,u,prev):
        self.t += 1
        i = self.t
        if i<10:
            return u if self.commands is None else np.array(self.commands[i])
        if self.role=="overlap" and i<20:
            return self.overlap(None,x,q,ref,stride,lo,hi,u,prev)
        if self.role=="memory" and i<15:
            if i==10 and x is not None:
                self.y = self.bank.read(x,q,ref)[1].mean(0)
            if self.y is not None:
                v = u.copy()
                v[:5] = np.clip((np.clip(self.y[i-10],lo[:5],hi[:5])-ref[:5])/stride[:5],-.8,.8)
                return v
        return u


def run(part):
    p = check()
    with np.load(forecast.MODEL) as z, np.load(recall.BANK) as b:
        model,bank = forecast.Forecast(z),recall.Library(b)
    with S.C.speed.fast_court():
        mentor.worker([part],"teacher")
        for i in range(part,len(p["cases"]),4):
            c = p["cases"][i]
            f = ROOT/f"trial-{i:02}.json.gz"
            if f.exists():
                assert _read(f)["protocol"]==_hash(PLAN)
                continue
            start = process_time()
            old = A.grade_record(c["origin"],c["point"])
            with patch.object(S.M.C.core,"draw",A.DRAW), S.C.NEAR.local.partner.enabled([]):
                s,commands,notes = prepare(c,old)
                t = s["cut"]["t"]
                results = {}
                for prep in PREP:
                    for end in FINISH:
                        mod = Intervention(commands if prep=="guide" else None,end,model,bank)
                        r = fast.short_grade(c,s,mod)
                        assert r["legal"] in (0,1)
                        assert r["commands"][:10]==(commands if prep=="guide" else old["actions"][t:t+10])
                        results.setdefault(prep,{})[end] = r
                assert bool(results["stock"]["base"]["legal"])==c["paid"]
            _write(f,dict(protocol=_hash(PLAN),i=i,cut=s["cut"],commands=commands,notes=notes,
                          results=results,cpu=process_time()-start))
            print(i,c["id"],[[int(v["legal"]) for v in a.values()] for a in results.values()],flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2","3"])
    v = ap.parse_args().mode
    design() if v=="design" else run(int(v))
