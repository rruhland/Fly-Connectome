"""CL903. Shared local motor prediction with command and feedback histories."""
import numpy as np

IMPULSE=np.array([0.,.25,.5,.25,0.,0.,0.,0.])


class Model:
    """One ridge fit per axis. Persist sufficient statistics across activations."""

    def __init__(self, feedback=True):
        self.feedback=feedback
        self.gram=np.tile(np.eye(8)*.25,(3,1,1))
        self.rhs=np.tile(IMPULSE*.25,(3,1))
        self.begin()

    def begin(self):
        self.q=self.last=None
        self.previous=np.zeros(3)
        self.velocity=np.zeros(3)
        self.commands=np.zeros((3,8))

    def step(self,q,u,update=True):
        """Read q, learn the last transition, then predict the effect of u."""
        q,u=np.asarray(q,float),np.asarray(u,float)
        dq=np.zeros(3) if self.q is None else q-self.q
        if self.last is not None and update:
            self.gram+=self.last[:,:,None]*self.last[:,None,:]
            self.rhs+=self.last*dq[:,None]
        self.commands[:,1:]=self.commands[:,:-1].copy()
        self.commands[:,0]=u-self.previous
        x=self.commands.copy()
        if self.feedback:
            x[:,5:]=np.stack((self.previous-q,dq,self.velocity),axis=1)
        self.previous,self.q,self.velocity,self.last=u.copy(),q.copy(),dq,x
        w=np.linalg.solve(self.gram,self.rhs[...,None])[...,0]
        return (x*w).sum(axis=1)

    def train(self,q,u):
        self.begin()
        for x,y in zip(q,u,strict=True):
            self.step(x,y)
        self.begin()
        return self

    def rotate(self):
        self.gram=np.roll(self.gram,-1,axis=0)
        self.rhs=np.roll(self.rhs,-1,axis=0)
        return self
