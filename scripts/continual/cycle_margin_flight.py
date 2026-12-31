"""CL2027. Continuous vertical flight over fixed offline integer witnesses."""
from functools import lru_cache
from time import process_time
import math
import numpy as np
from scipy.optimize import brentq

from .cycle_margin_replay import model, unique, save
from . import cycle_reserve_model as laws

GRAVITY = 9.81
BALLS = ("soft","weak","combined","lively")
OFFSETS = (-10,-5,-2,0,2,5,10)


@lru_cache(maxsize=None)
def demand(n,law):
    if law!="soft":
        return laws.demand(n,law)
    v = GRAVITY*n/60.
    return dict(e=.55,k=.55,need=v*.45/1.55,rise=v*v/(2*GRAVITY))


def material(closing,law):
    if law!="combined":
        return demand(6,law)["e"]
    ratio,damping = laws.damping()
    b = damping*closing
    if b<=1.e-6:
        e = 1.-2.*b/3.
    else:
        target = math.log1p(b)-b
        e = brentq(lambda x:math.log1p(-b*x)+b*x-target,0.,min(1.,.99999999999/b))
    return (e-ratio)/(1.+ratio)


def transition(w,d,dt):
    exp = np.exp(-d*dt)
    c = exp*np.cos(w*dt)
    s = exp*np.sin(w*dt)/w
    return c+d*s,s,-(w*w+d*d)*s,c-d*s


class Surface:
    """Clock zero is the .96 boundary, where the first velocity segment begins."""
    def __init__(self,p,rates):
        self.n = n = len(rates)
        self.period = n/30.
        base = model.mapping(np.where(np.isin(np.arange(len(p)),[130,135]),0.,p),n)
        self.speed = model.motions(base,rates[None])[0].reshape(n,22)[:,-1]
        self.z = np.cumsum(np.r_[0.,self.speed])/30.
        assert abs(self.z[-1])<1.e-10
        self.modes = []
        for w,d,gain,*_ in p[128:138].reshape(2,5):
            a = np.array(transition(w,d,1./30.)).reshape(2,2)
            force = np.array([0.,1.])-a[:,1]
            current = np.zeros(2)
            for b in self.speed:
                current = a@current+force*b
            origin = np.linalg.solve(np.eye(2)-np.linalg.matrix_power(a,n),current)
            states = [origin]
            for b in self.speed:
                states.append(a@states[-1]+force*b)
            np.testing.assert_allclose(states[-1],origin,atol=1.e-12)
            self.modes.append((w,d,gain,np.array(states)))
        # Verify agreement of every interval-average speed with the signed DP model.
        at = (np.arange(n)[:,None]+model.earlier.END).ravel()
        height = self.state((np.r_[0.,at]-.96)/30.)[0]
        actual = np.diff(height)/np.tile(model.earlier.DURATION,n)
        reference = model.motions(model.mapping(p,n),rates[None])[0]
        np.testing.assert_allclose(actual,reference,rtol=1.e-9,atol=1.e-10)

    def state(self,t):
        tick = np.remainder(np.asarray(t)*30.,self.n)
        segment = np.minimum(tick.astype(int),self.n-1)
        dt = (tick-segment)/30.
        base = self.speed[segment]
        z,v,a = self.z[segment]+dt*base,base,np.zeros_like(base)
        for w,d,gain,states in self.modes:
            x0 = states[segment,0]
            u0 = states[segment,1]-base
            aa,ab,ba,bb = transition(w,d,dt)
            x = aa*x0+ab*u0
            u = ba*x0+bb*u0
            z = z+gain*x
            v = v+gain*u
            a = a-gain*(2.*d*u+(w*w+d*d)*x)
        return z,v,a

    def roots(self,need):
        # Sample each smooth piece independently. A jump cannot establish equality.
        at = np.linspace(1.e-8,1.-1.e-8,33)
        grid = (np.arange(self.n)[:,None]+at)/30.
        error = self.state(grid)[1]-need
        i,j = np.nonzero(error[:,1:]*error[:,:-1]<=0.)
        for lo,hi in zip(grid[i,j],grid[i,j+1],strict=True):
            yield brentq(lambda t:self.state(t)[1]-need,float(lo),float(hi),xtol=1.e-14)

    def encounter(self,phase,v):
        """First closing crossing on the freely moving centered ballistic arc."""
        z = self.state(phase)[0]

        def gap(dt):
            return z+dt*(v-.5*GRAVITY*dt)-self.state(phase+dt)[0]
        t = np.arange(1,1601)*.0005
        vals = gap(t)
        found = np.flatnonzero(vals<=0.)
        if not len(found) or found[0]==0:
            return None
        i = found[0]
        dt = brentq(gap,t[i-1],t[i],xtol=2.e-14)
        apex = min(max(v/GRAVITY,0.),dt)
        return float(dt),float(apex*(v-.5*GRAVITY*apex)),float(vals[:i].max())


def radius(e,k,a):
    det = e*k
    trace = 1.+det+(1.+k)*(1.+e)*a/GRAVITY
    return max(math.sqrt(det),.5*(abs(trace)+math.sqrt(max(0.,trace*trace-4.*det))))


def roots(surface,law):
    want = demand(surface.n,law)
    v = GRAVITY*surface.period/2.
    for t in surface.roots(want["need"]):
        _,u,a = surface.state(t)
        after = u+material(v+u,law)*(v+u)
        if abs(after-v)>1.e-9:
            raise ArithmeticError("Inconsistent rebound")
        arc = surface.encounter(t,after)
        if arc is None or abs(arc[0]-surface.period)>1.e-8:
            continue
        if arc[1]<.045 or u<=.05:
            continue
        rho = radius(want["e"],want["k"],a)
        yield dict(phase=t,lift=float(u),acceleration=float(a),rho=rho,clearance=arc[2],rise=arc[1])


def run(surface,law,t):
    incoming = -GRAVITY*surface.period/2.
    hits = []
    # Initial lift plus eight genuine returns, without resetting the vertical flight.
    for _ in range(9):
        z,u,_ = surface.state(t)
        closing = u-incoming
        if closing<=0.:
            break
        departure = u+material(closing,law)*closing
        result = surface.encounter(t,departure)
        if result is None:
            break
        dt,rise,clearance = result
        hits.append([float(x) for x in (t,z,u,incoming,departure,dt,rise,clearance)])
        if dt<.045:
            break
        incoming = departure-GRAVITY*dt
        t += dt
    scores = {}
    for label,threshold,gap in (("rise",.045,0.),("both",.045,.045),("strict",.050,.050)):
        success = [u>.05 and dt>=.045 and h>=threshold and a>=gap
                   for _,_,u,_,_,dt,h,a in hits]
        scores[label] = int(np.cumprod(success).sum())
    return dict(hits=hits,**scores)


def evaluate(group,p):
    found = {law:[] for law in BALLS}
    for row in group["results"]:
        for source in ("rates","window_rates"):
            surface = Surface(p,np.asarray(row[source]))
            for law in BALLS:
                for data in roots(surface,law):
                    found[law].append(dict(data,source=source,n=surface.n))
    out = {}
    for law,options in found.items():
        if not options:
            out[law] = None
            continue

        def order(x):
            clear = x["clearance"]>=.045
            return (not (clear and x["rho"]<1.),not clear,x["rho"],-x["clearance"])
        selected = min(options,key=order)
        n,source = selected["n"],selected["source"]
        rates = next(row[source] for row in group["results"] if row["period"]==n)
        surface = Surface(p,np.asarray(rates))
        checks = [run(surface,law,selected["phase"]+delta*.001) for delta in OFFSETS]
        if checks[OFFSETS.index(0)]["rise"]<9 and selected["rho"]<1.:
            raise ArithmeticError("Nominal stable orbit lost")
        out[law] = dict(selected=selected,candidates=options,trials=checks)
    return dict(tool=group["tool"],body=group["body"],cases=out)


def main():
    start = process_time()
    panels = {}
    for name in ("desk","faster"):
        panels[name] = [evaluate(group,p) for group,p in unique(name)]
        for law in BALLS:
            for item in panels[name]:
                case = item["cases"][law]
                if case:
                    x = case["selected"]
                    print(name,law,item["tool"],item["body"],x["n"],round(x["rho"],3),
                          round(x["clearance"]*1000.,1),[t["both"] for t in case["trials"]],flush=True)
    save("flight.json.gz",dict(panels=panels,cpu=process_time()-start,offsets=OFFSETS))


if __name__=="__main__":
    main()
