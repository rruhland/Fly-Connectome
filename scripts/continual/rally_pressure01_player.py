"""CL2101. Optional five-joint replacement from a public forecast, encoder and camera."""
from dataclasses import dataclass
from pathlib import Path
from copy import deepcopy
from hashlib import sha256

import numpy as np

from . import rally_pressure01_load as early
from .rally_pressure01_load import support,actor,fit,live,ROOT

CALIBRATION=ROOT/"calibration.npz"
BANK=actor.prior.BANK


@dataclass(frozen=True)
class Skill:
    body:tuple
    student:actor.Student
    lag:fit.inverse.Inverse
    maps:dict


def load(files):
    """Load direct constants. No arena, transcript, game, grade or roster is read."""
    from scripts.experimental import tt1065_rotary_transfer as optical
    files.update([CALIBRATION,BANK,optical.MODEL,Path(__file__),
                  *(Path(m.__file__) for m in (optical,early,support,actor,actor.motor,
                       actor.prior,fit,live,live.eye,live.eye.cam,fit.inverse))])
    with np.load(BANK,allow_pickle=False) as data:
        student=actor.Student(**dict(data))
    with np.load(CALIBRATION,allow_pickle=False) as data:
        body=optical.Arm(),data["shift"]
        lag=fit.inverse.Inverse(data["gram"],data["rhs"],int(data["n"]))
        maps={}
        for k in fit.WINDOWS:
            m=maps[k]=live.eye.Map()
            m.keys=list(data["keys"+str(k)])
            m.values=list(data["values"+str(k)])
            assert len(m.keys)==len(m.values)==402
    return Skill(body,student,lag,maps)


class Memory:
    """One writable map per learner. Call finish on reset, recovery and match end."""
    def __init__(self,skill,*,writes=True,mode="pooled"):
        if mode not in ("pooled","combined","load"):
            raise ValueError(mode)
        self.skill,self.writes,self.mode=skill,writes,mode
        self.maps=deepcopy(skill.maps)
        self.current=None

    def start(self,limits,f):
        self.finish()
        self.current=Window(self,limits,f)
        return self.current

    def observe(self,p):
        return self.writes and fit.learn(self.skill.body,self.maps,p)

    def finish(self):
        previous,self.current=self.current,None
        if previous is None:
            return False
        return self.observe(previous.public())

    def signature(self):
        h=sha256()
        for k in fit.WINDOWS:
            h.update(np.asarray(self.maps[k].keys).tobytes())
            h.update(np.asarray(self.maps[k].values).tobytes())
        return dict(rows=[len(self.maps[k].keys) for k in fit.WINDOWS],digest=h.hexdigest(),
                    mode=self.mode,writes=self.writes)


class Window:
    """One cue through the ordinary recovery trigger or the 46th issued command."""
    def __init__(self,memory,limits,f):
        self.memory=memory
        self.f=np.array(f)
        self.limits=np.asarray(limits)[:,:5]
        self.x,self.q,self.ref=[],[],[]
        self.policy=None
        self.loaded=False

    def public(self):
        return dict(x=self.x,q=np.array(self.q),ref=np.array(self.ref),f=self.f)

    @property
    def takeover(self):
        return self.loaded or (self.policy is not None and self.policy.info is not None)

    def step(self,x,q,ref,original):
        k=len(self.x)
        if k>=46:
            return original
        q,ref=np.array(q[:5]),np.array(ref[:5])
        self.x.append(None if x is None else np.array(x))
        self.q.append(q)
        self.ref.append(ref)
        if k==0:
            m=self.memory
            self.loaded=m.mode!="pooled" and early.eligible(q,ref,self.f)
            args=(m.skill.body,m.maps,m.skill.student,self.limits,m.skill.lag,self.f)
            if self.loaded:
                self.policy=early.Stroke(*args,self.x,"paid")
            elif m.mode!="load":
                self.policy=support.Stroke(*args,"pooled")
        if self.loaded:
            return self.policy(k,q,ref)
        if self.policy is not None:
            return self.policy.step(self.x[-1],q,ref,original)
        return original


def extend(base):
    """Attach Memory as ordinary.pressure. Preserve ordinary recovery and requests."""
    class Controller(base):
        def point(self):
            self.ordinary.pressure.finish()
            super().point()

        def step(self,receipt,x,q,ref,view):
            a=self.ordinary
            n=len(a.requests)
            original=super().step(receipt,x,q,ref,view)
            memory=a.pressure
            if a.recovering:
                memory.finish()
                return original
            if len(a.requests)>n:
                memory.start(self.limits,a.player.f)
            if memory.current is None:
                return original
            u=memory.current.step(x,q,ref,original)
            if len(memory.current.x)==46:
                memory.finish()
            self.previous=np.array(u[:5])
            return u
    return Controller
