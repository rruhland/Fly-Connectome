"""A direct goal-conditioned readout shared by all active joints and scenes."""
import numpy as np

MAX_H = 6
SCALE = .045
ROLES = ('online','frozen','shuffled','cold','paced','immediate')


def encode(q):
    unit = 2*np.pi/4096
    return unit*np.rint(np.asarray(q)/unit)


def features(delta,v,slack,h):
    """Use joint-relative end displacement to share statistics across axes."""
    d = delta/(h*SCALE)
    a,b = v/SCALE,slack/SCALE
    x = np.stack((d,a,b,np.tanh(d),np.tanh(a),np.tanh(b),np.tanh(d-a),np.tanh(d-b)),axis=-1)
    return np.concatenate((x,x/h),axis=-1)


def fit(q,ref,shuffle=False):
    """One contribution per sampled joint and horizon, normalized per trajectory."""
    rng = np.random.default_rng(300)
    q = encode(q)
    v = np.diff(q,axis=1,prepend=q[:,:1])
    xx,xy = np.zeros((16,16)),np.zeros(16)
    for h in range(1,MAX_H+1):
        delta = q[:,h:]-q[:,:-h]
        if shuffle:
            delta = delta[rng.permutation(len(delta))]
        x = features(delta,v[:,:-h],(ref-q)[:,:-h],h).reshape(-1,16)
        y = np.diff(ref,axis=1)[:,:delta.shape[1]].ravel()/SCALE
        w = len(q)/(MAX_H*len(y))
        xx += w*(x.T@x)
        xy += w*(x.T@y)
    return xx,xy


class Motor:
    """Use only current feedback, the requested posture and remaining time."""
    def __init__(self,role,prior,stride):
        assert role in ROLES
        self.role = role
        self.stride = np.asarray(stride)
        self.xx = np.eye(16)*.1
        self.xy = np.zeros(16)
        if role in ('frozen','online','shuffled'):
            self.xx += prior[0]
            self.xy += prior[1]
        self.memory = []
        self.labels = 0

    def step(self,q,ref,goal,h):
        if not 1<=h<=MAX_H:
            raise ValueError('remaining ticks out of range')
        if self.role in ('immediate','paced'):
            inc = (goal-ref)/(h if self.role=='paced' else 1)
        else:
            v = q-self.memory[-1][0] if self.memory else np.zeros_like(q)
            if self.memory and self.role!='frozen':
                # Only the currently achieved goal labels these past actions.
                for lag,(start,r,speed) in enumerate(reversed(self.memory),1):
                    x = features(q-start,speed,r-start,lag)
                    after = self.memory[1-lag][1] if lag>1 else ref
                    y = (after-r)/SCALE
                    self.xx += x.T@x/len(q)
                    self.xy += x.T@y/len(q)
                    self.labels += 1
            x = features(goal-q,v,ref-q,h)
            inc = SCALE*(x@np.linalg.solve(self.xx,self.xy))
            self.memory.append((q.copy(),ref.copy(),v))
            self.memory = self.memory[-MAX_H:]
        return np.clip(inc/self.stride,-.8,.8)
