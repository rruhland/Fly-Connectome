"""CL1896. React to a deceleration during descent, or wait for the first rise."""
from math import tanh

import numpy as np

from . import setup_generalization as observer, depth_practice as skill, rim_authority as reach

GRAVITY = 9.81/20000.  # held radii per ms squared
ROLES = ("base","activation","low","slow","mixed","early","reverse","rise","mirror","late",
         "stale","position","positive","negative","lever","plus","minus")


def cue(read, position, speed):
    return dict(read=read, position=position, speed=speed,
                amplitude=tanh((position+.22*speed)/40.))


def decide(points, encoders, prior):
    """points are retained (read ms, stamp ms, gap, dx) from activation in time order."""
    if prior is None or prior["position"] is None:
        return {}
    incoming = prior["speed"]["reset"]/.45
    remembered = prior["speed"]["carry"]
    events = dict(activation=cue(0.,prior["position"],remembered))
    seen = []
    for p in points:
        read, stamp, gap, x = p
        if stamp > read or read < 0 or seen and (stamp <= seen[-1][1] or read < seen[-1][0]):
            raise ValueError("Frame order")
        if seen:
            _, t, y, x0 = seen[-1]
            speed = observer.velocity((t,x0),(stamp,x),read,encoders)
            if speed is not None and gap < min(y,3.8):
                events.setdefault("low",cue(read,20.*x,speed))
            if len(seen)>=2:
                _, start, z, _ = seen[-2]
                dt, prev = stamp-t, t-start
                if y < min(z,gap,3.8):
                    if speed is not None:
                        events.update(rise=cue(read,20.*x0,speed), stale=cue(read,20.*x0,remembered),
                                      position=cue(read,20.*x0,0.))
                        events.setdefault("early",events["rise"])
                        events.setdefault("mixed",events["rise"])
                    break
                if (speed is not None and gap < 3.8 and gap < y < z and max(dt,prev)<=85.
                        and "slow" not in events):
                    expected = dt*((z-y)/prev+.5*GRAVITY*(dt+prev))
                    short = expected-(y-gap)
                    if short >= .65:
                        fraction = float(np.clip(short/(1.55*expected),.25,1.))
                        v = (speed-(1.-fraction)*incoming)/fraction
                        events.update(slow=cue(read,20.*x,v),early=cue(read,20.*x,v),
                                      mixed=cue(read,20.*x,speed))
        seen.append(p)
    return events


def commands(x, events, w):
    """All alternatives share exactly the same input until their first public cue."""
    source = dict(late="rise",mirror="rise",reverse="early",lever="rise",positive="rise",
                  negative="rise",plus="rise",minus="rise")
    acts, starts = [], {}
    for k in ROLES:
        p = events.get(source.get(k,k))
        if p is None:
            starts[k] = None
            acts.append(x)
            continue
        cut = int(round(p["read"]*.03)) + int(k=="late")
        if abs(p["read"]*.03-round(p["read"]*.03))>1.e-6:
            raise ValueError("Expected a simulated read")
        starts[k] = cut
        phase = np.arange(max(0,len(x)-cut))/4.
        a = -p["amplitude"] if k in ("mirror","reverse") else p["amplitude"]
        if k in ("positive","negative","plus","minus"):
            a = 1. if k in ("positive","plus") else -1.
        if k in ("lever","plus","minus"):
            u = x.copy()
            u[cut:,2::11] += a*skill.dose(phase)[:,0,None]*reach.DEPTH
        elif cut < len(x):
            u = skill.apply(x,cut,skill.dose(phase),a*w[None],1)[0]
        else:
            u = x
        acts.append(u)
    return np.stack(acts), starts
