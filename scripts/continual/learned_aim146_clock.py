"""Rolling desk evaluator and public actor. No interfaces to an actual arm."""
from functools import lru_cache
from pathlib import Path
import ctypes as ct
from unittest.mock import patch

import numpy as np

from . import keep_motion135_panel as desk, clock_power132_verify as verify
from .learned_aim146_lab import actor, rig, fast, PROFILES
from .clock_power132_verify import physics, reader, clock, TICK

CPP = Path(__file__).with_suffix(".cpp")


@lru_cache(maxsize=1)
def initializer():
    lib = rig.blade.compile_source(physics.source()+"\n"+CPP.read_text())
    # Both builds use the identical Rig92 structure.
    if lib.bytes92() != physics.library().bytes92():
        raise ValueError("incompatible event fields")
    fn = lib.prepare146
    fn.argtypes = physics.library().reset92.argtypes+[ct.c_int,rig.blade.ARRAY]
    fn.restype = ct.c_int
    return fn


class Field(physics.Field):
    """Only the q origin is translated for motion grading. Geometry is absolute."""
    def __init__(self, original, target, *, law=None, tool="desk_pitch"):
        super().__init__(original,law=law,tool=tool)
        self.target = np.asarray(actor.triple(target,16),float)
        path = rig.play.initialization(self.target)[1:]
        self.prefix = rig.vector(np.vstack((path,np.tile(self.target,(36,1)))))
        block = np.empty((len(self.prefix)*22+1,26))
        if initializer()(self.mem,rig.vector(original),rig.body._law(self.law),
                         rig.NAMES.index(tool)-1,self.prefix,len(self.prefix),block):
            raise ValueError("invalid preparation")
        self.pre = block[:-1]
        self.settled = block[-1,2:5].copy()
        self.start[0] = block[-1]
        self.start[0,2:5] = 0.
        self.samples[0] = self.start[0]

    def receive(self,ack,pitch):
        if np.max(np.abs(pitch)) > 34:
            raise ValueError("invalid local receipt")
        super().receive(ack,np.asarray(pitch)+self.target)

    def read(self,now):
        start = self.count+1
        q,rows = super().read(now)
        rows[start:,2:5] -= self.settled
        return q-self.target,rows

    def summary(self):
        dense = self.pre
        path = dense[:,6:9]*1000.
        q = dense[21::22,2:5]
        measured = np.vstack((np.zeros(3),q))
        issued = np.vstack((np.zeros(3),self.prefix))
        v = np.diff(issued,axis=0)
        assert abs(v).max()<=3 and abs(np.diff(v,axis=0,prepend=np.zeros((1,3)))).max()<=2
        start = len(q)-36
        return dict(reads=start,settled=self.settled.tolist(),
                    target=self.target.tolist(),late_counts=np.ptp(q[-12:],axis=0).tolist(),
                    measured=abs(np.diff(measured,axis=0)).sum(axis=0).tolist(),
                    reversals=verify.rapid(measured),
                    motion=rig.play.s.audit.motion(np.stack((issued,measured))).tolist(),
                    approach_mm=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()),
                    settle_mm=float(np.linalg.norm(np.diff(path[22*start-1:],axis=0),axis=1).sum()),
                    late_mm=float(np.linalg.norm(np.diff(path[-22*12:],axis=0),axis=1).sum()),
                    peak=np.max(abs(self.samples[:self.count+1,2:5]+self.settled),axis=0).tolist())


def shifted(p,target):
    home = p.copy()
    home[1:4] += np.asarray(target)*TICK
    return home


class Control(desk.bench.earlier.parent.Controller):
    """Use the same active motor and confirmed reference as in short practice."""
    def predict(self,observation):
        first = self.zero is None
        proposal = super().predict(observation)
        if first:
            if proposal.enabled:
                raise ValueError("no initial reference")
            self.zero = self.home.copy()
            self.last_q = np.rint((np.asarray(observation.q)[1:4]-self.home[1:4])/TICK)
            self.measured = self.last_q+self.offset
        cue = proposal.cue
        if cue is not None and (self.point is None or cue.stamp!=self.point[0]):
            found = next(f for f in observation.frames if f.stamp==cue.stamp)
            if not found.stamp <= found.processed <= observation.time:
                raise ValueError("bad acquisition time")
            lateral = found.ball[0]*.076/observation.blade[2]
            if self.point is not None:
                stamp,x = self.point
                dt = cue.stamp-stamp
                if .010 <= dt <= .100:
                    self.marks.append((cue.stamp,(lateral-x)/dt,proposal.enabled))
                elif proposal.enabled and not self.active_mark:
                    self.missing_turn = True
            elif proposal.enabled:
                self.missing_turn = True
            self.active_mark |= proposal.enabled
            self.point = cue.stamp,lateral
        return proposal

    def infer(self,ref,rate,q,dq,cue):
        u = super().infer(ref,rate,q,dq,cue)
        if self.latest != cue.stamp:
            self.arrived = self.when
            self.latest = cue.stamp
        z = desk.app.motor.raw(self.extra,u,rate,ref,q,dq,self.when-self.arrived)
        local = fast.projection(z,ref,rate,self.profile)
        return fast.projection(local,ref+self.offset,rate,self.profile)

    def flow(self):
        return None if self.missing_turn else actor.reading(self.marks)


class Skill(desk.bench.Skill):
    def __init__(self,w,name,mode):
        super().__init__(w[:48],"fixed")
        self.profile = PROFILES[name]
        self.extra = w[48:].tolist()
        self.filter = desk.bench.earlier.parent.motor.Skill(w[:48],mode)

    def session(self,params,target):
        with patch.object(desk.bench.earlier.parent,"Controller",Control):
            a = super().session(params)
        a.profile = self.profile
        a.extra = self.extra
        a.latest = a.point = a.measured = None
        a.active_mark = a.missing_turn = False
        a.marks = []
        a.offset = np.asarray(actor.triple(target,16))
        return a


def replay(record,attempt,player,params,target):
    """No simulated parameters are passed here."""
    a = player.session(params,target)
    last = None
    for n,step in enumerate(attempt.steps):
        obs,r = step.observation,step.receipt
        gap = bool(r is not None and record["exchanges"][n].get("idle_gap"))
        req = clock.request(a, verify.shadow.public(obs),gap,False,last)
        if r is None:
            assert req.ended and req.reason == "expired" and not any(req.change)
            continue
        assert req.enabled == obs.active and not req.ended
        assert tuple(x+y for x,y in zip(obs.ref,req.change,strict=True)) == r.issued
        a.accept(r)
        last = record["exchanges"][n]
    return a
