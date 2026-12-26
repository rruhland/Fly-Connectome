"""CL1185. Separate postural error from mounting error after a flight."""
from dataclasses import dataclass
from statistics import mean
import numpy as np


def pose(trace):
    """Completed, public observations. Return None for an absent first forecast."""
    when = None
    for t in trace:
        if t['effect']['n']:
            break
        if req:=t['effect']['request']:
            when = req['time']-.5
    if when is None or not trace[0]['obs']['now']<=when<=trace[-1]['obs']['now']:
        return None
    times = [t['obs']['now'] for t in trace]
    return float(np.interp(when,times,[sum(t['encoder']) for t in trace]))


@dataclass
class Example:
    wrist: list
    command: float
    measured: float


def example(wrist,lesson,origin,actual):
    if not wrist or lesson['adjusted'] is None:
        return None
    y = lesson['adjusted']
    return Example(wrist,y-sum(origin),y-(sum(origin) if actual is None else actual))


def predict(model,initial,entries,wrist):
    """Transform each earlier tilt into the current wrist view before combining."""
    def recall(e):
        if e is None or not e.wrist or not wrist:
            return None
        x = np.subtract(wrist,e.wrist)
        def energy(k):
            return float(x@model[k]['precision']@x)+model[k]['logdet']
        dist = energy('local')
        if dist>energy('other'):
            return None
        shift = float(x@model['slope'])
        return dist,e.command+shift,e.measured+shift
    ref = recall(initial)
    anchor = initial.command if ref is None else ref[1]
    seen = [(v[0],i,*v[1:]) for i,e in enumerate(entries) if (v:=recall(e)) is not None]
    if seen:
        _,index,command,measured = min(seen)
    else:
        index,command,measured = None,anchor,anchor
    old = [v[2] for v in seen]
    new = [v[3] for v in seen]
    votes = [anchor] if ref or not seen else []
    return dict(source=index,n=len(seen),values=dict(anchor=anchor,nearest=command,measured=measured,
                reverse=2*command-measured,pool=mean(votes+old),credit=mean(votes+new),
                blend=mean(votes+[measured]),pair=mean(votes+[command])))
