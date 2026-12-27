"""CL1921. Public prefix to predicted face speed at the next camera low."""
from dataclasses import dataclass, field
import numpy as np

from . import low_return, velocity_match as motor, velocity_match_face as blade

RULES = ("generic","ready","rigid","past","carry","latest","first","current","reverse",
         "revision","initial","clock")
TIMES = ("adjusted","revision","initial","clock")
TICK = 360./4096.


@dataclass
class Evidence:
    reads: list
    views: list
    u: np.ndarray
    q: np.ndarray
    age: float
    req: low_return.Request | None
    incoming: float | None


def observe(trace, detections, complete=False):
    """When predicting, stop before consuming the triggering read's action."""
    reads, frames = [], []
    start = None
    for i,t in enumerate(trace):
        now = t["obs"]["now"]
        reads.append((now,t["encoder"]))
        frames.append(t)
        if t["choice"] and t["started"]:
            if start is None:
                start = i
            if not complete and t["effect"]["n"]>=1:
                break
        if t["stopped"] and not complete:
            return
    else:
        if not complete or start is None:
            return
    if start==0:
        raise ValueError("Missing settled command")
    views = [d for d in detections if d["gate"]["read"] <= now]
    if now <= reads[start][0] or len(reads)-start < 2:
        return
    req = low_return.request(frames,views)
    if not complete and (req is None or req.at!=now):
        return
    # Final issued value is deliberately excluded, even for completed evidence.
    u = np.array([r["issued"][1:4] for r in frames[start-1:-1]])/TICK
    q = np.array([r[1] for r in reads[start-1:]])/TICK
    if u.shape!=(len(q)-1,3) or not np.isfinite(u).all() or not np.isfinite(q).all():
        raise ValueError("Bad pitch data")
    if complete:
        fit = low_return.clock.align(low_return.clock.centerline(views,reads))
        age,incoming = fit["age"],None
    else:
        age = req.age
        incoming = -t["effect"]["request"]["incoming"]
    return Evidence(reads,views,u,q,age,req,incoming)


@dataclass
class Fit:
    joint: motor.Memory = field(default_factory=motor.Memory)
    face: blade.Face = field(default_factory=blade.Face)

    def learn(self,e):
        # The final issued value is a hold so only previous writes predict q.
        self.joint.learn(np.vstack((e.u,e.u[-1])),e.q)
        self.face.learn(e.views,e.reads,e.age)

    def add(self,other):
        """Pool independent movement statistics without doubling the face prior."""
        out = Fit()
        for k in ("mass","drive"):
            setattr(out.joint,k,getattr(self.joint,k)+getattr(other.joint,k))
            setattr(out.face,k,getattr(self.face,k)+getattr(other.face,k)-getattr(out.face,k))
        return out


def speed(e,at,response,face):
    """Use actual encoder increments for elapsed reads, then hold the last target."""
    du = np.diff(e.u,axis=0)
    prediction = np.column_stack([np.convolve(u,w) for u,w in zip(du.T,response,strict=True)])
    prediction[:len(du)] = np.diff(e.q[1:],axis=0)
    motion = np.convolve(prediction@blade.SCALE,face)
    # The first command occurs at start. Its first velocity sample is at start+.5.
    t = 30.*(at-e.reads[-1][0]) + len(du)
    return float(np.interp(t,np.arange(len(motion))+.5,motion,left=0.,right=0.))


@dataclass
class Memory:
    history: Fit = field(default_factory=Fit)
    latest: Fit = field(default_factory=Fit)
    first: Fit | None = None
    errors: list = field(default_factory=list)

    def update(self,e):
        if e is None:
            return
        self.latest = Fit()
        self.latest.learn(e)
        self.history = self.history.add(self.latest)
        if self.first is None:
            self.first = self.latest
        lesson = low_return.observe(e.views,e.req)
        if lesson is not None:
            self.errors.append(lesson)

    def predict(self,e,ready,offset):
        if e is None:
            return
        request = e.req
        current = Fit()
        current.learn(e)
        combined = self.history.add(current)
        body,face = combined.joint.estimate(ready),combined.face.response()
        earlier = self.first or Fit()
        recent = self.latest.add(current)
        fits = dict(generic=(motor.GENERIC,blade.RIGID),ready=(ready,blade.RIGID),
                    rigid=(body,blade.RIGID),carry=(body,face),reverse=(body,2.*blade.RIGID-face))
        for k,fit in (("past",self.history),("latest",recent),("first",earlier),("current",current)):
            fits[k] = fit.joint.estimate(ready),fit.face.response()
        aligned = request.original+.040-e.age
        times = dict(adjusted=aligned+offset,revision=request.original,initial=request.motor,
                     clock=aligned+(np.mean(self.errors) if self.errors else offset))
        estimates = {k:speed(e,times.get(k,times["adjusted"]),*fits.get(k,(body,face))) for k in RULES}
        return dict(index=request.index,at=request.at,age=e.age,aligned=request.fitted,
                    incoming=e.incoming,times=times,speeds=estimates)


def decide(rule, forecast, material):
    """Guard mixed movement with a speed and height estimate at the current prefix."""
    if material < .70 or rule=="material" or forecast is None:
        return material>=.70
    if forecast["times"].get(rule,forecast["times"]["adjusted"])<=forecast["at"]:
        return True
    v = forecast["speeds"][rule]*.001
    outgoing = material*forecast["incoming"]+(1.+material)*v
    return v>.050 and outgoing>=np.sqrt(2.*9.81*.050)
