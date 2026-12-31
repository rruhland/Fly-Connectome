"""CL1968. Offline responsive camera replay with an optical research cue."""
from dataclasses import asdict, replace
import json
import numpy as np

from . import field_session_score as s, field_context as ctx
from . import release_optics, release_optics_images as images
from . import rebound_error as motor
from . import rebound_error_active as later


class Optics:
    """Replace only the experimental engage observation in CL1958."""
    def __init__(self,gate):
        if gate not in ("paired","cross","strict"):
            raise ValueError("Invalid research cue")
        self.observer = release_optics.Observer()
        self.gate = gate
        self.images = None

    def observe(self,obs):
        visible = self.observer.read(obs.time,obs.blade,obs.frames,self.images)
        if self.gate=="strict":
            return visible.strict
        cue = visible.paired if self.gate=="paired" else visible.cross
        return replace(visible.strict,engage=cue)


class Delivery:
    def __init__(self,pair,observer):
        self.pair,self.observer = pair,observer

    def step(self,data):
        frames = self.pair.step(data)
        self.blade = self.pair.blade
        self.observer.images = getattr(self.pair,"images",None)
        return frames


def view(seed,scene,changed,gate):
    # Keep the rig and delivery laws common until the scene changes.
    mode = "mjpg" if gate=="cross" else "proxy"
    model = s.view(scene,changed,mode)
    side,wrist = model._streams
    pair = s.cam.Cameras(seed,mode=mode,side=side.cfg,wrist=wrist.cfg,rig=side.rig)
    if gate=="cross":
        return images.Render(pair,seed,"drop")
    return pair


def trial(weights,p,seed,scene,*,changed=False,gate="paired",details=False,normalized=False):
    session = s.session.Session(weights)
    session.vision = Optics(gate)
    pair = Delivery(view(seed,scene,changed,gate),session.vision)
    row,log,dense = s.run(p,session,pair,details=True)
    trace = motor.Trace(normalized=normalized)
    earlier = ctx.Trace()
    for obs,proposal,receipt in log:
        trace.observe(obs,proposal,receipt)
        earlier.observe(obs,proposal,receipt)
    feedback = trace.finish()
    alt = earlier.finish()
    row["evidence"] = None if feedback is None else asdict(feedback)
    row["next"] = later.measurement(trace)
    row["older"] = None if alt is None else asdict(alt)
    row["reason"] = next((q.reason for _,q,_ in log if q.ended),"timeout" if row["active"] else "waiting")
    row["late"] = bool(row["active"] and row["hits"] and row["start"]/30.>=row["hits"][0][3])
    # Keep a matched first half-second for smoothness after activation.
    t = row["start"]
    if row["end"]-t>=15:
        q = np.zeros((1,16,5))
        u = q.copy()
        q[0,1:] = dense[0,t:t+15,-1,s.c.Q]
        u[0,1:] = row["command"][t:t+15]
        row["early_issued"] = s.audit.motion(u)[0].tolist()
        row["early_measured"] = s.audit.motion(q)[0].tolist()
    row["max_ms"] = row.pop("decision_ms")
    return (row,log,dense) if details else row


def update(learner,row):
    if isinstance(learner,later.Memory):
        base = None if row["evidence"] is None else motor.Feedback(**row["evidence"])
        learner.observe(base,None if row["next"] is None else row["next"]["signal"])
    elif row["evidence"] is not None:
        learner.update(motor.Feedback(**row["evidence"]))
    state = json.loads(json.dumps(learner.save()))
    if isinstance(learner,later.Memory):
        check = later.Memory(learner.prior,learner.change,learner.gain,learner.variant)
    else:
        check = motor.Memory(learner.prior,learner.change,learner.mode)
    check.restore(state)
    np.testing.assert_array_equal(learner.weights(),check.weights())
    return check


def verify(row):
    u = np.array(row["command"])
    du = np.diff(u,axis=0,prepend=0.)
    assert np.max(abs(u))<=34. and np.max(abs(du))<=8.
    accel = np.diff(du,axis=0,prepend=0.)[row["start"]:row["end"]]
    assert np.max(abs(accel),initial=0.)<=4.
    assert not du[:row["start"]].any() and not du[row["end"]:].any()
    assert row["strict"]<=row["power"]<=row["all_power"]
    assert not u[:,[0,4]].any()
