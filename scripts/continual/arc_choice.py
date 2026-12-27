"""CL1863. Store lessons from delivered optical marks, then retrieve action values."""
from dataclasses import dataclass

import numpy as np

from . import arc_balance as sensor, visible_clearance as peak

ROLES = ("learn", "landing", "governed", "peak", "forget", "recent", "wrong", "height")
MOTORS = ("landing", "governed")


@dataclass(frozen=True)
class Lesson:
    powers: int
    reason: str
    ratio: float | None
    rise: float | None
    speed: float | None
    clearance: float | None

    def features(self):
        return np.array([min(4,self.powers)/1.25, float(self.reason=="censored")*.55,
                         ((self.ratio or .70)-.70)/.09, ((self.rise or 75.)-75.)/36.,
                         ((self.speed if self.speed is not None else .15)-.15)/.15,
                         float(self.rise is None)]).clip(-3., 3.)

    @property
    def measured(self):
        return self.reason not in ("missing", "censored") or self.powers>0


def observe(detections, encoders):
    o = sensor.observe(detections,encoders)
    peak_mm = peak.measure(peak.observe(detections))["peak"]
    reading = o["regular"]
    hits = reading["segments"]
    lift = hits[1] if len(hits)>1 else None
    return {role:Lesson(*sensor.credit(o,role), reading["ratio"],
                 lift["rise"] if lift else None,
                 lift["combined"] if lift and role!="height" else None, peak_mm)
            for role in ("balance", "height")}


def similar(a,b):
    return np.max(np.mean((a-b)**2,axis=1))<=1.


def retrieve(bank, key, recent=False):
    for j in reversed(range(len(bank))):
        old, action, lesson = bank[j]
        if (recent or similar(old,key)) and lesson.measured:
            return j
    return None


def vector(key, bank, j):
    old, action, lesson = bank[j]
    return np.concatenate((key.ravel()/np.sqrt(3.), (key-old).ravel()/np.sqrt(6.),
                           [.7*int(action=="governed")], lesson.features()))


def fit(histories):
    """Pair previous optical experience with the gain on the *following* drop.

    Each earlier action gives a separate lesson. The two hypothetical current
    readings supply a paired target offline. There is no unchosen feedback in use.
    """
    raw, differences = [], []
    for history in histories:
        for action in MOTORS:
            bank = []
            for key, lesson in history:
                j = retrieve(bank,key)
                if j is not None and all(l.measured for l in lesson.values()):
                    raw.append(vector(key,bank,j))
                    differences.append(lesson["governed"].powers-lesson["landing"].powers)
                bank.append((key,action,lesson[action]))
    return np.array(raw),np.asarray(differences)


def associate(model, x, forget):
    data, target = model
    diff = (data-x)**2
    dist = diff[:, :6].sum(1) if forget else diff.sum(1)
    # Use a soft local average, including a zero-advantage pseudo-observation.
    order = np.argsort(dist,kind="stable")[:10]
    weight = 1./(.5+dist[order])
    return float((target[order]@weight)/(1.+weight.sum()))


def choose(model, key, bank, role):
    if role not in ROLES:
        raise ValueError("Unrecognized role")
    if role in MOTORS:
        return role, None, None
    if role=="peak":
        for j in reversed(range(len(bank))):
            old, _, obs = bank[j]
            if similar(old,key) and obs.clearance is not None:
                return MOTORS[int(obs.clearance>=peak.THRESHOLD)], j, None
        return MOTORS[0], None, None
    if role=="forget":
        j = next((k for k in reversed(range(len(bank))) if similar(bank[k][0],key)),None)
    else:
        j = retrieve(bank,key,role=="recent")
    if j is None:
        return MOTORS[0], None, None
    x = vector(key,bank,j)
    gain = associate(model,x,role=="forget")
    return MOTORS[int(gain>.05)],j,gain


def history(model, requests, role):
    """Expose only one selected observation per step through a callback."""
    bank = []
    decisions = []
    for key, feedback in requests:
        act, j, gain = choose(model,key,bank,role)
        observation = feedback(act)
        label = act if role!="wrong" else MOTORS[1-MOTORS.index(act)]
        bank.append((key,label,observation))
        decisions.append(dict(action=act,source=j,gain=gain))
    return decisions
