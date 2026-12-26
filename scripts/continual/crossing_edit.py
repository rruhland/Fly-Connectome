"""CL1552. A single center edit at a predicted face crossing."""
from pathlib import Path
import numpy as np

from . import blade_error as model

ROOT = Path('artifacts/cl1552_crossing_edit')
LOCK = '34f485b05ab1b7b82a572c98ed78fe7cf399baaa2faf68f6630cab97e6dbbbff'
MAX_EDIT = .32


def features(q, f, pose, shift, index):
    """Center, unit face direction and point speed at a shared fractional read."""
    center,n = model.faces(q,pose,shift)
    ball = model.forecast(f,np.arange(q.shape[1])+model.start(f))
    change = np.diff(center,axis=1)*60
    rotation = np.diff(n,axis=1)*60
    # Backward differences at each integer read, including angular velocity.
    speed = ((change*n[:,1:]).sum(-1) -
             (rotation*(ball[1:]-center[:,1:])).sum(-1))
    return np.column_stack((model.interpolate(center,index),model.interpolate(n,index),
                            model.interpolate(speed[...,None],index-1)))


def pulse(length):
    t = np.arange(length)
    m = model.LEAD-3
    return np.where(t<m,np.sin(np.pi*(t+.5)/m)**2,0.)


def plan(settings, f, prefix, ref, rates):
    """Use only the last pair of encoder observations and already issued motor plan."""
    response,pose,shift,limits = settings
    def forward(commands):
        return model.predict(response,prefix,ref,commands,limits)
    base = forward(rates[None])
    cut = model.projected(base[0],f,pose,shift)
    if cut is None or cut['mm']<=1000*model.RADIUS:
        return np.zeros_like(rates),cut,None
    index = cut['index']
    wave = pulse(len(rates))[:,None]
    axis = np.eye(5)[:,None,:]*wave
    size = .01
    probes = np.clip(rates+size*np.concatenate((axis,-axis)),-.8,.8)
    values = features(forward(probes),f,pose,shift,index)
    plus,minus = np.split(values,2)
    jac = (plus-minus)/(2*size)
    target = np.r_[np.array(cut['vector'])*min(.7,100/cut['mm']),np.zeros(4)]
    scale = np.array([.012]*3+[.04]*3+[.12])
    design = jac/scale
    amp = np.linalg.solve(design@design.T+np.eye(5)/MAX_EDIT**2,design@(target/scale))
    edit = wave*np.clip(amp,-MAX_EDIT,MAX_EDIT)
    commands = np.clip(np.stack((rates,rates+edit,rates-edit)),-.8,.8)
    future = forward(commands)
    summary = describe(future,f,pose,shift,index)
    summary.update(amp=amp.tolist(),target=target.tolist())
    return edit,cut,summary


def describe(q, f, pose, shift, index):
    motion = features(q,f,pose,shift,index)
    return dict(change=(motion-motion[:1]).tolist(),
                crossing=[model.projected(tr,f,pose,shift) for tr in q])


class Actor:
    def __init__(self,settings,f,tape,sign):
        self.settings,self.f,self.tape,self.sign = settings,f,tape,sign
        self.start = model.start(f)
        self.stop = self.start+model.LEAD+model.WIDTH
        self.previous = None

    def __call__(self,j,q,ref):
        if j == self.start:
            self.ref = ref.copy()
            self.edit,self.cut,self.predicted = plan(self.settings,self.f,
                np.stack((self.previous,q)),ref,self.tape[self.start:self.stop])
        self.previous = q.copy()
        if self.start<=j<self.stop:
            return np.clip(self.tape[j]+self.sign*self.edit[j-self.start],-.8,.8)
        return self.tape[j]
