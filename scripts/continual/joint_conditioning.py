"""CL670. Conditional covariance of success and command given measured execution."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import follow_motion as prior,effect_modes as phase
from .follow_motion import bridge,job,Follow,codes

ROOT = Path('artifacts/cl670_joint_conditioning')
ROLES = ('rolling','untouched','joint','reverse','rotate','outcome')


def conditional(cov):
    # Columns are arm deviation (15), award (1) and current action (5).
    cross = cov[:,:15,15:]
    explained = np.linalg.solve(cov[:,:15,:15]+.01*np.eye(15),cross)
    residual = cov[:,15,15:]-np.einsum('ti,tij->tj',cross[:,:,0],explained)
    gain = residual[:,1:]/(.05+residual[:,:1])
    return explained[:,:,0],gain


def coefficients(samples,y,w):
    z = samples-samples.mean(axis=1,keepdims=True)
    outcome = y-y.mean(1,keepdims=True)
    label = np.broadcast_to(outcome[:,:,None,None],(*z.shape[:3],1))
    a = np.concatenate((z[:,:,:,:15],label,z[:,:,:,15:]),axis=3)
    a *= np.sqrt(w[:,None,None,None]/a.shape[1])
    x = a.reshape(-1,*a.shape[2:]).transpose(1,0,2)
    return x.transpose(0,2,1)@x


class Conditioned(Follow):
    def __init__(self,args,center,map_,goal,n,sign=1):
        super().__init__(*args)
        self.center,self.goal,self.sign = center,goal,sign
        self.beta,self.gain = map_
        self.n = n

    def __call__(self,j,q,ref):
        v = (q-self.previous)/self.stride if j else np.zeros(5)
        u = super().__call__(j,q,ref)
        if j>self.n:
            return u
        state = np.r_[(ref-self.initial)/self.stride,(q-ref)/self.stride,v]
        error = state-self.center[j]
        k = round(j*phase.LEAD/self.n)
        delta = np.clip(self.goal-self.beta[k]@error,-1.,1.)
        u = np.clip(u+self.sign*delta*self.gain[k],-.8,.8)
        self.last = u.copy()
        return u


class Readout(prior.Learned):
    def __init__(self,files,limits):
        super().__init__(files,limits)
        files.update((Path(__file__),Path(phase.__file__)))
        rows = bridge.load(files)
        self.train = {r['id'] for r in rows}
        samples,_,_ = bridge.examples(rows,limits)
        blocks = []
        for i,(_,n,r,s,u) in enumerate(samples):
            d = self.durations[i//8]
            x = codes(r,s,self.stride,np.arange(n))
            x[:,3] = u
            blocks.append(phase.normalize(x,d)[:phase.LEAD+1])
        self.samples = np.stack(blocks).reshape(len(rows),8,phase.LEAD+1,20)
        self.y = (np.array([r['side'] for r in rows])!=0).astype(float)

    def actors(self,key):
        a = super().actors(key)[1]
        ticks,values = map(np.stack,zip(*[(a.t,a.code),*a.next]))
        args = self.stride,self.prior[0],values,ticks
        n = round(key[2]*60)
        x = np.vstack((np.zeros((1,15)),values[:,:3].reshape(len(ticks),15)))
        center = np.stack([np.interp(np.arange(n+1),np.r_[0,ticks],row) for row in x.T],axis=1)
        cost = np.sum(((self.keys-key)/bridge.memory.SCALE)**2,axis=1)
        w = np.exp(-.5*(cost-cost.min())/max(.2,.5*np.partition(cost,7)[7]))
        w /= w.sum()
        goal = 1.-w@self.y.mean(1)
        gram = coefficients(self.samples,self.y,w)
        model = conditional(gram)
        rotate = conditional(coefficients(self.samples,np.roll(self.y,1,axis=1),w))
        simple = np.zeros_like(model[0]),gram[:,15,16:]/(.05+gram[:,15,15:16])
        return [Follow(*args),*(Conditioned(args,center,method,goal,n,sign)
            for method,sign in ((model,1),(model,-1),(rotate,1),(simple,1)))]


def run(slot):
    with patch.multiple(job,ROOT=ROOT,ROLES=ROLES),patch.object(bridge,'Bank',Readout):
        job.run(slot)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
