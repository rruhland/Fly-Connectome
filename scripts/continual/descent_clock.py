"""CL1215. Learn camera scale separately from normalized return time."""
from math import sqrt
from statistics import mean

from . import gap_bridge as bridge


def equivalent(pair,g):
    """Host stamp of first low and equivalent rest-to-impact time, ms."""
    a,b = pair
    dt = (b.frame-a.frame)/1000
    if not (0<dt<=.085 and b.gap>2 and g>0):
        return None
    speed = (a.gap-b.gap)/dt+g*dt/2
    flight = sqrt((speed/g)**2+2*(b.gap-2)/g)
    return b.frame+1000*(flight-speed/g),1000*flight


def prefix(marks,index):
    now = next((m.read for m in marks if m.read>0),None) if index else 0
    if now is None:
        return None
    available = [m for m in marks if m.read<=now and m.gap is not None]
    if len(available)<2 or available[-1].read!=now:
        return None
    return available[-2:]


class Clock:
    def __init__(self,g,ratio):
        self.g,self.ratio = g,ratio
        self.curvature = []
        self.flights = []

    def predict(self,pair):
        n = len(self.flights)
        out = {}
        for key,g,learn in [('both',self.g,True),('frozen',self.g,False),('scale',self.g,False),
                            ('response',self.g,True),('earth',-bridge.GRAVITY,True)]:
            if key in ('both','scale','earth'):
                g = mean([g,*self.curvature])
            current = equivalent(pair,g)
            if not current:
                return None
            t,d = current
            ratios = [i/(2*equivalent(p,g)[1]) for p,i,_ in self.flights] if learn else []
            ratio = mean([self.ratio,*ratios])
            out[key] = dict(first=t,second=t+2*ratio*d,g=g,ratio=ratio)
        if n:
            f = mean(r[2] for r in self.flights)
            out['mean'] = dict(first=f,second=f+mean(r[1] for r in self.flights))
            _,last,f = self.flights[-1]
            out['latest'] = dict(first=f,second=f+last)
        return dict(at=pair[-1].read,n=n,curves=len(self.curvature),values=out)

    def update(self,marks,pair,info):
        # Apply curvature only once the two later marks and first low are available.
        early = prefix(marks,0)
        later = [m for m in marks if m.read>0]
        if info['state']!='in window':
            return
        if early and len(later)>=2 and later[1].gap is not None and later[1].frame<info['first']:
            g = -bridge.fit(*[(m.frame/1000,m.gap) for m in [*early,later[1]]])
            if g>0:
                self.curvature.append(g)
        if pair and equivalent(pair,self.g) and 'interval' in info:
            self.flights.append((pair,info['interval'],info['first']))
