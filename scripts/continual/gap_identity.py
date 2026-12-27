"""CL1651. Estimate where a side center should reappear, without the candidate."""
from copy import deepcopy

import numpy as np

from . import wrist_bridge as optics

METHODS = ('hold','velocity','gravity','wrist','reset','frozen','carry','side')
WIDTH = 12


class Memory:
    def __init__(self):
        self.gram = np.eye(WIDTH)*8.
        self.rhs = np.zeros((WIDTH,2))
        self.count = 0

    def teach(self,x,y):
        self.gram += np.outer(x,x)
        self.rhs += np.outer(x,y)
        self.count += 1

    def predict(self,x):
        return x @ np.linalg.solve(self.gram,self.rhs)


def wrist_features(data,side,hand):
    seen,features = {},[]
    for t,now,_,w,encoder in data:
        if t > now or w and w['stamp'] > now:
            raise ValueError('Unavailable image')
        f = None
        if w and w['ball'] and now-w['stamp'] <= .068 and abs(t-w['stamp']) <= .052:
            stamp = w['stamp']
            prior = max((s for s in seen if s < stamp),default=None)
            seen[stamp] = np.asarray(w['ball'])
            if prior is not None:
                f = optics.coordinates(side,hand,seen[stamp],seen[prior],stamp-prior,
                                       t-stamp,np.asarray(encoder),'carry')
        features.append(f)
    return features


def motion(data,features,radius,i):
    """Skip side observation i-1 completely. Neither its label nor i's is consulted."""
    ta,_,a,_,enc0 = data[i-2]
    t,_,_,_,enc1 = data[i]
    if a is None or not .040 <= t-ta <= .085:
        return None
    j = next((k for k in range(i-3,-1,-1) if data[k][2] is not None),None)
    if j is None or not 0 < ta-data[j][0] <= .085:
        return None
    base = np.array(a[:2])
    dt = ta-data[j][0]
    speed = (base-data[j][2][:2])*(t-ta)/dt/radius
    gravity = speed + np.array([0.,.5*9.81*(t-ta)*(t-ta+dt)/.020])
    starts = dict(hold=np.zeros(2),velocity=speed,gravity=gravity)
    numeric = np.r_[np.zeros(6),np.subtract(enc1,enc0),speed,1.]
    paired = None
    if features[i] is not None and features[i-2] is not None:
        delta = features[i]-features[i-2]
        paired = np.r_[delta,speed,1.]
        starts['wrist'] = np.array([speed[0],delta[0]])
    return dict(base=base,starts=starts,x=paired,side=numeric)


class Session:
    def __init__(self):
        self.carry = Memory()
        self.side = Memory()

    def offer(self,data):
        """Commit clean-history lessons only after every forecast that hides their label."""
        assert all(a[0]<b[0] and a[1]<=b[1] for a,b in zip(data,data[1:]))
        side = optics.median_ball(d[2] for d in data[:12])
        hands = {w['stamp']:w['ball'] for _,_,_,w,_ in data[:12] if w and w['ball']}
        hand = optics.median_ball(hands.values())
        radius = float(side[2])
        features = wrist_features(data,side,hand)
        reset = Memory()
        frozen = deepcopy(self.carry)
        pending,output = [],{}

        def learn(record):
            _,x,z,side_x,side_z = record
            self.carry.teach(x,z)
            reset.teach(x,z)
            self.side.teach(side_x,side_z)

        for i in range(14,len(data)):
            while pending and pending[0][0] < data[i-1][1]:
                learn(pending.pop(0))
            d = motion(data,features,radius,i)
            if d is None:
                continue
            forecasts = d['starts']
            forecasts['side'] = forecasts['velocity']+self.side.predict(d['side'])
            if d['x'] is not None:
                for k,model in (('carry',self.carry),('reset',reset),('frozen',frozen)):
                    forecasts[k] = forecasts['wrist']+model.predict(d['x'])
            output[i] = dict(points={k:(d['base']+radius*x).tolist() for k,x in forecasts.items()},
                             incoming=float(forecasts['velocity'][1]),
                             reset=reset.count,prior=frozen.count,carry=self.carry.count)
            # A label from the original history may be used in later independent forks.
            mark = data[i][2]
            if mark is not None and d['x'] is not None:
                y = (np.array(mark[:2])-d['base'])/radius
                pending.append((data[i][1],d['x'],y-forecasts['wrist'],d['side'],y-forecasts['velocity']))
        for item in pending:
            learn(item)
        return radius,output
