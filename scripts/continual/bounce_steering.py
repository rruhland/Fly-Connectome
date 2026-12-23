"""Identify and use a lateral response from issued movements and visible returns."""
from collections import deque
from dataclasses import dataclass

import numpy as np

from .bounce_return import Crossing


@dataclass
class Turn:
    start: float
    contact: float
    offset: np.ndarray
    velocity: np.ndarray
    face: np.ndarray
    cue: np.ndarray
    target: np.ndarray | None = None
    measured: np.ndarray | None = None
    changed: bool = False
    issued: float | None = None

    def features(self):
        x = np.vstack((np.eye(2),self.offset/.04,self.velocity/.12,self.face/.02))
        return x/np.maximum(1.,np.linalg.norm(x,axis=1,keepdims=True)/4)

    def record(self,stamp,position):
        if self.measured is None or not self.changed:
            return None
        y = np.vstack(((self.target-self.face)/.01,(self.measured-self.face)/.01,
                       (position-self.offset)/.02))
        return dict(start=self.start,contact=self.contact,issued=self.issued,
                    crossing=stamp,x=self.features().tolist(),z=(self.cue/.04).tolist(),
                    y=y.tolist())


class Probe:
    def __init__(self,seed):
        self.rng = np.random.default_rng(seed)

    def choose(self,turn):
        angle = self.rng.uniform(-np.pi,np.pi)
        return .04*np.array([np.cos(angle),np.sin(angle)])

    def learn(self,record):
        pass


class Steering:
    """One cue per arrival, credit only with an acknowledged movement and a return."""
    def __init__(self,player,policy):
        self.player,self.policy = player,policy
        self.update = player.update
        self.current = None
        self.pending = deque()
        self.records = []
        self.turns = []
        self.last = None
        player.update = self.read

    def before(self,t,q):
        self.t = t
        self.pose = self.player.arm.pose(q)[0]

    def read(self,packet):
        self.update(packet)
        p = self.player
        end,xy,v = packet
        lead = end-p.tick
        # The private odd tick immediately precedes the next send step.
        contact = self.t+(lead-p.tick%2)/60
        current = self.current
        if current is not None and contact-current.contact>.12:
            self.current = current = None
        if (current is None and 5<=lead<=11 and v[2]<-.25 and
                (not self.turns or contact-self.turns[-1].contact>.14)):
            current = Turn(self.t,contact,np.asarray(xy)-self.pose[:2],v[:2].copy(),
                           self.pose[3:5].copy(),np.zeros(2))
            cue = np.asarray(self.policy.choose(current),float)
            if cue.shape!=(2,) or not np.isfinite(cue).all() or np.linalg.norm(cue)>.0400001:
                raise ValueError("Invalid lateral cue")
            current.cue = cue.copy()
            self.current = current
            self.pending.append(Crossing(current))
            self.turns.append(current)
        if current is not None and abs(contact-current.contact)<.12 and self.t<=current.contact+.035:
            extra = np.r_[current.cue,0.]
            p.cue[0] += extra-p.axis*(p.axis@extra)

    def commit(self,row):
        t,ack = row["sampled"],row["ack"]
        ref = np.asarray(row["ref"][:5])
        target = np.asarray(row["issued"][:5])
        if (row["late"] or not np.isfinite([t,ack]).all() or t>ack or
                not np.isfinite([ref,target]).all() or
                (self.last is not None and (not .016<=t-self.last[0]<=.055 or
                 self.last[1]>t or not np.allclose(ref,self.last[2],atol=1.e-8,rtol=0.)))):
            self.pending.clear()
            self.current = self.last = None
            return
        self.last = t,ack,target.copy()
        for pending in self.pending:
            turn = pending.point
            if ack<=turn.contact:
                turn.target = self.player.arm.pose(target)[0,3:5].copy()
                turn.changed |= bool(np.any(abs(target-ref)>1.e-8))
                turn.issued = ack
            elif (turn.issued is not None and turn.issued<t and
                  turn.contact<=t<=turn.contact+.04 and turn.measured is None):
                turn.measured = self.player.arm.pose(np.asarray(row["q"][:5]))[0,3:5].copy()

    def capture(self,stamp,relative):
        while self.pending and (self.pending[0].expired or
                stamp-self.pending[0].point.contact>=.65 or
                (len(self.pending)>1 and stamp>self.pending[1].point.contact+.04)):
            self.pending.popleft()
        if not self.pending:
            return
        result = self.pending[0].capture(stamp,relative)
        if result is not None:
            turn = self.pending.popleft().point
            record = turn.record(*result)
            if record is not None:
                self.records.append(record)
                self.policy.learn(record)


def response(records,order=None):
    """The last row measures the response to one assigned 0.04 m/s deviation."""
    z = np.array([r["z"] for r in records])
    if order is not None:
        z = z[order]
    features = np.concatenate((np.array([r["x"] for r in records]),z[:,None]),axis=1)
    x = features.transpose(0,2,1).reshape(-1,6)
    y = np.array([r["y"] for r in records]).transpose(0,2,1).reshape(-1,3)
    return np.linalg.solve(x.T@x+np.eye(6)*2.,x.T@y)


class Center:
    """Update the two-axis response only on measured, optically labelled turns."""
    def __init__(self,examples,mode="online"):
        if mode not in ("online","fixed","location","reverse"):
            raise ValueError("Unknown steering mode")
        self.mode = mode
        self.gram = np.eye(6)*2.
        self.rhs = np.zeros((6,3))
        self.count = 0
        for record in examples:
            self._update(record)

    def _update(self,record):
        x = np.vstack((record["x"],record["z"]))
        y = np.asarray(record["y"])
        if (x.shape!=(6,2) or y.shape!=(3,2) or not np.isfinite(x).all()
                or not np.isfinite(y).all() or not
                record["start"]<=record["issued"]<=record["contact"]<record["crossing"]):
            raise ValueError("Invalid turn")
        self.gram += x@x.T
        self.rhs += x@y.T
        self.count += 1

    def learn(self,record):
        if self.mode not in ("fixed","location"):
            self._update(record)

    def fit(self):
        return np.linalg.solve(self.gram,self.rhs)

    def choose(self,turn):
        fit = self.fit()
        command,measured,effect = fit[-1]
        if min(command*measured,measured*effect)<=0 or abs(effect)<1.e-6:
            return np.zeros(2)
        predicted = turn.offset.copy()
        if self.mode!="location":
            predicted += .02*(fit[:-1,2]@turn.features())
        return self.adjust(predicted,effect)

    def adjust(self,predicted,effect):
        radius = np.linalg.norm(predicted)
        if radius<=.035:
            return np.zeros(2)
        units = np.clip(-.5*(radius-.035)/(.02*effect),-1.,1.)
        if self.mode=="reverse":
            units = -units
        return (.04*units/radius)*predicted


class Regularized(Center):
    """Invert the measured response continuously, with unit ridge in probe units."""
    def adjust(self,predicted,effect):
        units = -effect/(1+effect**2)*(predicted/.02)
        if self.mode=="reverse":
            units = -units
        return .04*units/max(1.,np.linalg.norm(units))
