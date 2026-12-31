"""CL2092 numeric replay. Use strict Ready v3 observations before their receipts.

No simulator, device, checkpoint or clock access. A logged idle gap can be
accepted only from a verified sequence with no pending or active movement.
"""
from dataclasses import dataclass,replace
from math import isfinite
from statistics import median

from . import ready_transfer85 as policy
from .ready_transfer85 import reader,base,Curve,Trace

TICK = base.TICK


def arrival(now, processed):
    """Reactive idle period from up to nine completed native side exposures.

    All times in host seconds. No influence on actual actuator settings or
    active cadence. The recorded consuming read remains authoritative in replay.
    """
    if len(processed)<5:
        return None
    data = processed[-9:]
    times = [t for t,done in data]
    costs = [done-t for t,done in data]
    gaps = [b-a for a,b in zip(times,times[1:])]
    if (not isfinite(now) or any(not isfinite(t) or not t<=done<=now for t,done in data)
            or now-data[-1][1]>=.064 or max(costs)>.035 or min(gaps)<.015 or max(gaps)>.09):
        return None
    period = median(gaps)
    if not .028<period<.056 or 3*sum(abs(g-period)<=.0015 for g in gaps)<2*len(gaps):
        return None
    dt = times[-1]+period+median(costs)+.006-now
    if dt<.012 and now-times[-1]<period:
        dt += period
    return max(.022,min(.042,dt/2 if dt>.042 else dt))


def public(event):
    return replace(event,home=None,limits=None,since_activation=None,start=None,
                   frames=tuple(replace(f,point=None) for f in event.frames))


class Actor(policy.Player):
    """The CL2085 neutral readout, preserving optical timestamps on idle gaps."""
    def __init__(self, model, curve):
        super().__init__(model,curve,0)
        self.idle = False
        self.idle_gaps = 0

    def predict(self, obs, *, idle_gap=False):
        # Ordinary observations, including every active read, share the
        # original alignment, continuity checks, optical track and readout.
        if not idle_gap:
            return super().predict(obs)
        ok = (self.idle and self.pending is None and self.when is not None
              and not self.active and not self.stop and obs.valid and not obs.hold and not obs.resumed
              and self.expected==obs.ref==self.home and .008<=obs.time-self.when<=.085
              and not .016<=obs.time-self.when<=.055)
        if not ok:
            self.stop = self.stop or "feedback interrupted"
            return super().predict(obs)
        if len(obs.q)!=5 or not all(map(isfinite, (*obs.q,*obs.ref,obs.time))):
            raise ValueError("Invalid idle encoder reading")
        self.idle_gaps += 1
        self.when,self.pending = obs.time,obs.ref
        # No fictional intermediate read, no reset of the held lock. A real
        # batch may include two distinct side frames and just one wrist mark.
        frames,tracker = obs.frames,self.tracker
        prior = max([tracker._wrist,*(f.wrist_stamp for f in frames[:-1] if f.wrist is not None)])
        vision = tracker.observe_frames(obs.time,obs.blade,frames)
        gate = base._paired(vision,tracker._rest,list(tracker._track.points)[-3:],
                            frames[-1] if frames else None,prior)
        cue,fresh = self.screen.read(frames,obs.blade,vision.stamp,obs.time)
        self.active = bool(fresh and gate=="paired")
        q = base.counts(obs.q,self.zero)[1:4]
        change = (0.,)*5
        if self.active:
            change = self._infer((0,0,0),q,base._subtract(q,self.last_q),cue)
        self.last_q = q
        self.gate,self.visibility,self.strict = gate,vision.reason,vision.engage
        return base.Proposal(change,self.active,False,"new exposure" if self.active else "waiting",
                             cue,gate=="paired",vision.rebound)

    def accept(self, receipt):
        before = self.pending
        super().accept(receipt)
        self.idle = (not self.stop and not self.active and receipt.valid and receipt.wrote is False
                     and receipt.retained is False and receipt.issued==before)


@dataclass
class Review:
    proposals: list
    attempt: reader.Attempt
    memory: Curve
    gaps: int
    reasons: list


def replay(record,model,curve):
    """Do not select observations from later activation or endpoint labels."""
    actor,trace = Actor(model,curve),Trace()
    proposals = []
    reasons = []
    for event in reader.iter_events(record):
        if isinstance(event,reader.Observation):
            if event.start is None:
                continue
            # The strict reader has already validated exactly this idle
            # status before exposing the corresponding measurement.
            gap = record["exchanges"][len(proposals)].get("idle_gap",False)
            obs = public(event)
            start = event.start
            p = actor.predict(obs,idle_gap=gap)
            proposals.append(p)
        elif isinstance(event,reader.Receipt):
            actor.accept(event)
            trace.observe(obs,p,event)
            if event.hold or event.resumed or not event.valid or event.ack-start>.050+1e-8:
                reasons.append("interrupted exchange")
    attempt = reader.parse(record)
    reasons.extend(attempt.reasons)
    if actor.stop not in (None,"expired"):
        reasons.append(actor.stop)
    if not trace.ref:
        reasons.append("no overlapping active receipts")
    arcs = policy.guarded(trace.points[:28]) if trace.enabled else ()
    if not arcs:
        reasons.append("no supported turn")
    if not reasons:
        lag = policy.response(trace.ref,trace.q) if len(trace.q)>=9 else None
        curve = curve.update(arcs,lag)
    return Review(proposals,attempt,curve,actor.idle_gaps,list(dict.fromkeys(reasons)))
