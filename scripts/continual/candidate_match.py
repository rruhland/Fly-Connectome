"""CL1653. Self-supervised matching of paired ball centers across short gaps."""
from copy import deepcopy

import numpy as np

from . import gap_identity as bridge

MODES = ('wrist','side','frozen','reset','carry')
GRAVITY = 9.81/.020


class Classifier:
    """Balanced regression of visible (+1) versus displaced (-1) detections."""
    def __init__(self):
        self.gram = None
        self.rhs = None
        self.n = 0

    def teach(self,x):
        # Equal mass for the center and all jittered negatives together.
        if self.gram is None:
            self.gram = 2.*np.eye(x.shape[1])
            self.rhs = np.zeros(x.shape[1])
        self.n += 1
        self.gram += np.outer(x[0],x[0])+x[1:].T@x[1:]/(len(x)-1)
        self.rhs += x[0]-x[1:].mean(axis=0)

    def predict(self,x):
        return x@np.linalg.solve(self.gram,self.rhs)


def expected(points,features,faces,radius,i):
    """Do not use either of the two latest side centers. Units are paused radii."""
    t = points[i][0]
    ta,_,anchor,_,_ = points[i-2]
    dt = t-ta
    if anchor is None or not .040<=dt<=.085:
        return None
    j = next((k for k in range(i-3,-1,-1) if points[k][2]),None)
    if j is None or not 0<ta-points[j][0]<=.085:
        return None
    base = np.asarray(anchor[:2])
    interval = ta-points[j][0]
    speed = (base-points[j][2][:2])/radius/interval
    v = speed[1]+.5*GRAVITY*interval
    down = v*dt+.5*GRAVITY*dt**2
    face = faces[i-2] or faces[i]
    if not face:
        return None
    gap = max(0.,(face[1]-base[1])/radius-1)
    incident = np.sqrt(v*v+2*GRAVITY*gap)
    remaining = max(0.,dt-(incident-v)/GRAVITY)
    up = down-1.7*incident*remaining
    available = features[i] is not None and features[i-2] is not None
    hand = (features[i][0]-features[i-2][0]) if available else up
    return dict(x=float(speed[0]*dt),y=float(speed[1]*dt),gravity=float(down),
                rebound=float(up),wrist=float(hand),paired=available,center=base,
                velocity=float(v),after=float(remaining/dt))


def cues(p,candidates,radius):
    x,y = ((candidates-p['center'])/radius).T
    dx = x-p['x']
    wy = y-p['wrist']
    wrist = 1.-np.hypot(dx,wy)
    if not p['paired']:
        wrist[:] = -100.
    def similarity(z):
        return [np.exp(-.5*(z/s)**2) for s in (.25,.6,1.5)]
    side = [np.ones(len(y)),*similarity(dx)]
    for key in ('y','gravity','rebound'):
        delta = y-p[key]
        side.extend(similarity(delta))
        side.extend(similarity(np.hypot(delta,dx)))
    extra = [*similarity(wy),*similarity(np.hypot(wy,dx))]
    extra += [p['after']*q for q in extra]
    side.extend(p['after']*q for q in side[1:])
    return dict(wrist=wrist,side=np.column_stack(side),
                both=np.column_stack(side+[q*p['paired'] for q in extra]))


def jitter(rng):
    theta = rng.uniform(0,2*np.pi,8)
    distance = rng.uniform(.5,2.5,(8,1))
    return np.vstack((np.zeros((1,2)),distance*np.column_stack([np.cos(theta),np.sin(theta)])))


def inputs(data,faces):
    side = bridge.optics.median_ball(r[2] for r in data[:12])
    hand = bridge.optics.median_ball({w['stamp']:w['ball'] for _,_,_,w,_ in data[:12]
                                     if w and w['ball']}.values())
    features = bridge.wrist_features(data,side,hand)
    for i in range(14,len(data)):
        if data[i][2] and data[i][1]>data[11][1]:
            p = expected(data,features,faces,side[2],i)
            if p is not None:
                yield i,p,float(side[2])


def practice(records,rng):
    both,side = Classifier(),Classifier()
    for data,faces in records:
        for i,p,radius in inputs(data,faces):
            if data[i-1][2]:
                candidates = data[i][2][:2]+radius*jitter(rng)
                x = cues(p,candidates,radius)
                both.teach(x['both'])
                side.teach(x['side'])
    return both,side


class Session:
    def __init__(self,both,side,rng):
        self.rng = rng
        self.bank = dict(frozen=deepcopy(both),carry=deepcopy(both),side=deepcopy(side))

    def offer(self,data,faces,shifts):
        self.bank['reset'] = deepcopy(self.bank['frozen'])
        pending = []
        results = {}
        def teach(values):
            for k in ('side','carry','reset'):
                self.bank[k].teach(values['side' if k=='side' else 'both'])
        for i,p,radius in inputs(data,faces):
            # Even in a clean prefix, exclude the intervening read from learning.
            while pending and pending[0][0] < data[i-1][1]:
                teach(pending.pop(0)[1])
            center = data[i][2][:2]
            if i in shifts:
                x = cues(p,center+radius*shifts[i],radius)
                pred = {k:m.predict(x['side' if k=='side' else 'both']) for k,m in self.bank.items()}
                pred['wrist'] = x['wrist']
                results[i] = dict(scores={k:a.tolist() for k,a in pred.items()},
                                  learned={k:m.n for k,m in self.bank.items()},
                                  turn=bool(p['y']*(center[1]-p['center'][1])<0),
                                  paired=p['paired'],radius=radius)
            if data[i-1][2]:
                pending.append((data[i][1],cues(p,center+radius*jitter(self.rng),radius)))
        for _,values in pending:
            teach(values)
        return results
