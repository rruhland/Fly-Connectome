"""Infer a partial return interval from three marks around a visible peak."""
from statistics import mean
from . import descent_clock as clock,rise_review as eye


def estimate(marks):
    """Read only up to the first peak following the first accepted low."""
    prefix,recent = [],[]
    low = None
    for m in marks:
        if low is None:
            prefix.append(m)
            initial = eye.inspect(prefix)
            if initial['state']!='in window':
                continue
            low = initial['first']
            recent = [v for v in prefix if v.frame>=low and v.gap is not None and v.dx is not None]
        elif m.dx is None or m.gap is None:
            continue
        else:
            recent.append(m)
        if len(recent)<3:
            continue
        a,b,c = recent[-3:]
        l,r = b.frame-a.frame,c.frame-b.frame
        if not 0<min(l,r)<=max(l,r)<=85:
            return None
        if b.gap<=a.gap or b.gap<c.gap:
            continue
        left,right = (b.gap-a.gap)/l,(c.gap-b.gap)/r
        curve = (left-right)/(l+r)
        peak = b.frame+(left-curve*l)/(2*curve)
        return dict(read=c.read,peak=peak,interval=2*(peak-low))
    return None


class Response:
    """Independent camera histories. Restore a complete label whenever available."""
    def __init__(self,g,prior):
        self.g = g
        self.ratios = {k:[prior] for k in ('frozen','complete','partial','masked')}

    def predict(self,prefix):
        pair = clock.prefix(prefix,0)
        start = clock.equivalent(pair,self.g) if pair else None
        if not start:
            return None
        first,duration = start
        return dict(first=first,duration=duration,
                    forecast={k:first+2*duration*mean(v) for k,v in self.ratios.items()},
                    used={k:len(v)-1 for k,v in self.ratios.items()})

    def learn(self,issued,interval,peak):
        if not issued:
            return
        scale = 2*issued['duration']
        if interval is not None:
            self.ratios['complete'].append(interval/scale)
            self.ratios['partial'].append(interval/scale)
        elif peak is not None:
            self.ratios['partial'].append(peak['interval']/scale)
        if peak is not None:
            self.ratios['masked'].append(peak['interval']/scale)
