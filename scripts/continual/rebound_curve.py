"""CL1913. Learn apparent elasticity from within-release optical contrasts."""
from dataclasses import dataclass,field
import numpy as np
from . import arc_balance

ANCHOR = 2.
QUERY = 1.
DEFAULT = .60
MODES = ("carry","latest","first","flat","level","reverse","mean","reset")


def contacts(detections):
    """Use no camera age, actuator profile, exact times or physics values."""
    f = arc_balance.arc.sight(detections)
    if not f:
        return []
    times = arc_balance.schedule([a.stamp/1000 for a in f])
    f = [arc_balance.replace(a,stamp=t*1000) for a,t in zip(f,times,strict=True)]
    arc = arc_balance.arc
    lows = arc.lows(f)
    out = []
    for j,t in enumerate(lows[:4]):
        h = arc.arc(f,t,lows[j-1] if j else -np.inf,lows[j+1] if j+1<len(lows) else np.inf)
        v = None if not h else arc.blade(f,h["time"])
        ratio = arc.rebound(h,v)
        if ratio is None:
            out.append(None)
        else:
            out.append([v-h["incident"],ratio])
    return out


def lesson(items):
    if not items or items[0] is None:
        return None
    u,r = items[0]
    if not np.isfinite([u,r]).all() or not 1.1<u<3. or not .25<r<.95:
        return None
    usable = [p for p in items[1:] if p is not None and .5<p[0]<u-.3 and .25<p[1]<.95]
    x = np.array([u-v for v,s in usable])
    y = np.array([s-r for v,s in usable]).clip(-.3,.3)
    return dict(u=u,r=r,xx=float(x@x),xy=float(x@y),n=len(usable),total=r+sum(s for v,s in usable))


def slope(records):
    return float(np.clip(sum(x["xy"] for x in records)/(.35+sum(x["xx"] for x in records)),-.3,.3))


@dataclass
class Memory:
    rows: list = field(default_factory=list)

    def update(self, record):
        if record is not None:
            self.rows.append(record.copy())

    def predict(self, now=None):
        """Predict on a standardized low-speed query before seeing this outcome."""
        rows = self.rows
        paired = [r for r in rows if r["xx"]]
        def estimate(anchors,b):
            if not anchors:
                return DEFAULT
            level = np.mean([v["r"]+(v["u"]-ANCHOR)*b for v in anchors])
            return float(np.clip(level+(ANCHOR-QUERY)*b,.2,.95))
        def anchor(v):
            return [now] if now is not None else v
        high = anchor(rows[-1:])
        b = slope(paired)
        all_hits = rows+([now] if now else [])
        return dict(carry=estimate(high,b),latest=estimate(high,slope(paired[-1:])),
                    first=estimate(anchor(rows[:1]),slope(paired[:1])),
                    flat=estimate(high,0.),level=estimate(anchor(rows),b),reverse=estimate(high,-b),
                    mean=sum(r["total"] for r in all_hits)/sum(1+r["n"] for r in all_hits)
                    if all_hits else DEFAULT,reset=DEFAULT)
