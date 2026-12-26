"""Online per-joint prediction from local motion and delayed servo errors."""
import numpy as np
from .feedback_motion import Feedback
from .cross_axis import STEP

LABELS = ('response','feedback','memory','state','axis')
LIMIT = 512


class Body:
    def __init__(self,prior):
        self.response = Feedback(prior)
        # Independent response with no autoregressive inputs.
        self.linear = Feedback(prior)
        self.linear.P[24:] = 0.
        self.states = np.empty((0,3,4))
        self.rows = np.empty((0,3,13))
        self.loss = np.zeros((len(LABELS),3))
        self.reset()

    def reset(self):
        self.response.reset()
        self.linear.reset()
        self.last = None
        self.previous = None
        self.x = None

    def probabilities(self):
        p = np.exp(-(self.loss-self.loss.min(axis=0))*.25)
        return p/p.sum(axis=0)

    def tick(self,u,q,learn=True):
        u,q = np.asarray(u,float),np.asarray(q,float)
        if u.shape!=(3,) or q.shape!=(3,) or not np.isfinite([u,q]).all():
            raise ValueError('Need three measured and three requested angles')
        if self.last is not None and learn:
            y = q-self.last
            record = np.column_stack([self.x,y])
            self.states = np.concatenate([self.states[1-LIMIT:],self.state[None]])
            self.rows = np.concatenate([self.rows[1-LIMIT:],record[None]])
            self.loss *= .97
            self.loss += np.minimum(5.,np.abs(y-self.previous)/STEP)
        base = self.linear.tick(u,q,learn)
        feedback = self.response.tick(u,q,learn)
        # Track the previous target's error before issuing this request.
        d = self.response.movement
        taps = self.response.commands
        state = np.column_stack([u-taps[:,0]-q,d[:,0],d[:,1],taps[:,0]])
        self.x = np.column_stack([d,taps])
        self.last = q.copy()
        options = np.tile(base,(len(LABELS),1))
        options[1] = feedback
        if len(self.rows):
            x = self.rows[:,:,:-1]
            y = self.rows[:,:,-1]
            diff = (x[:,:,:8]-self.x[:,:8]).reshape(len(x),24)
            dist = np.einsum('ij,ij->i',diff,diff)
            ix = np.argsort(dist,kind='stable')[:3]
            weights = 1/(STEP**2+dist[ix])
            residual = y[ix]-np.einsum('naj,aj->na',x[ix,:,4:],self.linear.w[:24].reshape(3,8))
            options[2] += (weights/weights.sum())@residual
            gap = ((self.states-state)/STEP)**2
            local = gap.sum(axis=2)
            # A moved axis may reflect load transferred by the others.
            shared = local.sum(axis=1,keepdims=True)
            for k,cost in enumerate((local+.25*shared,local),3):
                nearest = np.argsort(cost,axis=0,kind='stable')[:5]
                w = 1/(1+np.take_along_axis(cost,nearest,axis=0))
                options[k] = (w*np.take_along_axis(y,nearest,axis=0)).sum(axis=0)/w.sum(axis=0)
        self.state = state
        self.previous = options
        return dict(zip(LABELS,options,strict=True),adaptive=(self.probabilities()*options).sum(axis=0))
