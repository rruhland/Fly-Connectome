"""CL1399. Offline pitch forecast from public Ready measurements."""
import json
from pathlib import Path

import numpy as np
from . import pitch_stream as stream

WEIGHTS = Path(__file__).resolve().parents[2]/'artifacts/cl1398_gradual_drive/fit.json'


class Motor(stream.Motor):
    """Use one instance per attempt, sharing only the arm profile between attempts."""
    def __init__(self):
        super().__init__()
        policy = json.loads(WEIGHTS.read_text())
        self.clock = np.array(policy['clock'])
        self.follow = np.array(policy['w'])
        self.period = None
        self.revised = False

    def propose(self,h,ratio,speed,body,origin,u,v,prior):
        if self.period is None and self.revised and h<=0:
            s,f = (ratio-.64)/.10,(speed-2.1)/.35
            self.period = float(np.clip(self.clock@[1,s,f,s*f,s*s,h],2,11))
        if self.period is None:
            return super().propose(h,ratio,speed,body,origin,u,v,prior)
        h += self.period
        a = np.clip((ratio-.61)/.09,-2,2)
        f = (speed-2.1)/.35
        p = u.mean()
        active = np.zeros(3)
        if h>=-10:
            basis = np.exp(-.5*((np.arange(-9,10,2)-h)/1.75)**2)
            w = self.follow
            c,speed_ratio,fall,gain = w[:40].reshape(4,10)@basis
            raw = c+speed_ratio*a+fall*np.clip(f,-2,2)+gain*np.clip((np.asarray(body)-.45)/.32,-1.5,1.5)
            raw += w[40]*p/18+w[41]*(u-p)/12+w[42]*v/8
            active = np.clip(np.floor(raw+.5),np.maximum(-8,v-7),np.minimum(8,v+7))
        w = self.gains
        z = w[:5]@[1.,h,a,f,np.clip((prior-.62)/.11,-1,1)]
        blend = float(1/(1+np.exp(-np.clip(z,-35,35))))
        back = -w[5]*u+w[6]*v-w[7]*p
        d = np.floor(blend*active+(1-blend)*back+.5)
        d = np.clip(d,np.maximum(-8,v-4),np.minimum(8,v+4))
        return (np.clip(u+d,-34,34)-u).astype(int).tolist(),blend


class Attempt(stream.Attempt):
    def __init__(self,model,motor,body,delay):
        super().__init__(model,Motor(),body,delay)

    def _update(self,now):
        super()._update(now)
        self.motor.revised = self.revised is not None
