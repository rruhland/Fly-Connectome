"""Predict a future side-camera reading and learn from it when it arrives."""
from collections import deque
import numpy as np

HORIZON = .100


class Model:
    """Recursive least squares on observed lateral residuals, in metres."""
    def __init__(self):
        self.p = np.eye(12)/16.
        self.w = np.zeros(12)
        self.n = 0

    def learn(self,x,residual):
        k = self.p@x
        gain = k/(1.+k@x)
        self.w += gain*(residual-self.w@x)
        self.p -= np.outer(gain,k)
        self.n += 1


class Drop:
    def __init__(self,carried,delay):
        if not .015<=delay<=.085:
            raise ValueError('Invalid side-camera delay')
        self.models = dict(retained=carried,reset=Model())
        self.delay = delay
        self.still = []
        self.pending = deque()
        self.prev = None
        self.now = self.stamp = -np.inf
        self.last = None

    def label(self,stamp,y):
        # Each forecast gets at most one lesson, with no substitution for
        # missing marks. Use exposure time, not time of receipt.
        learned = []
        while self.pending and self.pending[0][0]<=stamp+.020:
            due,x,result = self.pending.popleft()
            if stamp-due>.020:
                continue
            for model in self.models.values():
                model.learn(x,y-result['shaft'])
            learned.append(dict(at=stamp,due=due,target=y,pred=result))
        return learned

    def tick(self,obs,encoder,old_command):
        now = obs['now']
        if not np.isfinite(now) or now<=self.now:
            raise ValueError('Nonincreasing time')
        self.now = now
        lessons = []
        for sample,(stamp,face) in zip(obs['samples'],obs['frames'],strict=True):
            if stamp>now+1.e-9 or stamp<=self.stamp:
                raise ValueError('Invalid frame delivery')
            self.stamp = stamp
            if face and not obs['allowed'] and len(self.still)<5:
                self.still.append(face)
            if sample is None:
                continue
            if abs(sample['t']-.5-stamp)>1.e-8:
                raise ValueError('Misaligned side mark')
            self.last = sample
            if len(self.still)==5 and face:
                origin = np.median(self.still,axis=0)
                # Side position is relative to the stationary paddle. Remove
                # the observed translation of its centre in the same frame.
                y = sample['y']-(face[0]-origin[0])*.076/origin[2]
                lessons.extend(self.label(stamp-self.delay,y))
        q = np.array(encoder)
        dq = q-self.prev if self.prev is not None else q*0
        self.prev = q
        v = obs['shaft']
        if not obs['allowed'] or v is None or self.last is None:
            return None,lessons
        z = self.last
        x = np.array([1.,v['y']/.05,v['vy']/.20,(v['raw_y']-v['y'])/.02,
                      (v['raw_vy']-v['vy'])/.2,z['z']/.20,z['vz']/2.,
                      (v['marks']-4.)/2,q.mean()/2,dq.mean()/.5,
                      (np.asarray(old_command)-q).mean(),(q[0]-q[2])/2])
        if not np.isfinite(x).all():
            raise ValueError('Invalid observed feature')
        shaft = v['y']+HORIZON*v['vy']
        result = dict(shaft=shaft,current=v['y'],raw=v['raw_y']+HORIZON*v['raw_vy'])
        for k,m in self.models.items():
            result[k] = float(shaft+m.w@x)
        self.pending.append((now+HORIZON,x,result))
        return result,lessons
