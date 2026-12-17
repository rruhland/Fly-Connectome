"""CL423. Estimate a residual acceleration from an ordinary optical path."""
import numpy as np

ROLES = ('original','cue','curve','frozen','cold','scrambled')


def curve(packets):
    arc = []
    for p in reversed(packets[-13:]):
        if p is None or p[4]>=-.85:
            break
        arc.append(p)
    if len(arc)<7:
        return np.zeros(3),len(arc)
    # Avoid the reversal when present. Limit the fit to ten complete intervals.
    v = np.array(arc[::-1][2:])[:,3:]
    mid = .5*(v[:-1]+v[1:])
    speed = np.linalg.norm(mid,axis=1)
    accel = -.13*speed[:,None]*mid+[0.,0.,-9.81]
    residual = v.copy()
    residual[1:] -= accel.cumsum(axis=0)/60.
    time = (np.arange(len(v))-(len(v)-1)/2.)/60.
    slope = time@residual/(time@time)
    return slope/speed.mean()*((len(v)-1)/10.),len(arc)


def key(f,c):
    forecast = (f-[0.,1.1,.4,0.,-3.5,.6])/[.25,.2,.10,1.,1.,1.5]
    return np.r_[1.,forecast,np.clip(c/.1,-3.,3.)]


class Memory:
    def __init__(self):
        self.xx = 5.*np.eye(10)
        self.xy = np.zeros((10,6))

    def read(self,x):
        return x@np.linalg.solve(self.xx,self.xy)

    def write(self,x,y):
        self.xx += np.outer(x,x)
        self.xy += np.outer(x,y)


def sequence(train,held):
    models = {k:Memory() for k in ROLES}
    def feature(r,k):
        return key(np.array(r['first']),np.zeros(3) if k=='cue' else np.array(r['curve']))
    rng = np.random.default_rng(423)
    # Randomize prior examples only. Use draws from that prior during held updates.
    def substitute(r,i):
        return dict(r,curve=train[i]['curve'])
    for r,i in zip(train,rng.permutation(len(train)),strict=True):
        if r['later'] is not None:
            for k,m in models.items():
                if k not in ('original','cold'):
                    x = feature(substitute(r,i) if k=='scrambled' else r,k)
                    m.write(x,np.subtract(r['later'],r['first']))
    out = []
    for r in held:
        before = {k:(np.array(r['first'])+m.read(feature(r,k))).tolist() for k,m in models.items()}
        out.append(dict(r,predictions=before))
        if r['later'] is not None:
            for k,m in models.items():
                if k not in ('original','frozen'):
                    x = feature(substitute(r,rng.integers(len(train))) if k=='scrambled' else r,k)
                    m.write(x,np.subtract(r['later'],r['first']))
    return out
