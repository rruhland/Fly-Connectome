"""CL578. Use held-out action prediction to learn how fast to adapt the body."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import effect_resolution as drive, local_inverse as local, loss_retest as panel
from .effect_resolution import runner,prior,base,source

ROOT = Path('artifacts/cl578_inverse_mix')
ROLES = ('mix','fixed','frozen','empty','rapid','opposite')


def parameters(p):
    return np.linalg.solve(p.gram,p.target[...,None])[...,0]


class Mix:
    """Horizon-wise least squares combination evaluated before each new label."""
    def __init__(self,model,reverse=False):
        self.fast = deepcopy(model)
        local.temporary(self.fast,'diagonal')
        self.stride = model.stride
        self.old = parameters(model)
        self.quick = parameters(self.fast)
        self.gram = np.broadcast_to(np.eye(4),model.gram.shape)
        self.n = model.n
        self.num = np.zeros(len(self.old))
        self.den = np.ones(len(self.old))
        self.reverse = reverse
        self.trace = []
        self.combine()

    def combine(self):
        weight = np.clip(self.num/self.den,0.,1.)
        self.w = 1.-weight if self.reverse else weight
        self.target = self.old + self.w[:,None]*(self.quick-self.old)

    def observe(self,q,ref,learn):
        if not learn:
            raise ValueError('Mix requires streaming observations')
        p = self.fast
        n = len(p.recent)
        if n:
            # The same public labels will update the rapid expert only after scoring.
            v = (q[:5]-p.previous)/self.stride
            recent = np.stack(p.recent[::-1])
            gap = (q[:5]-recent[:,0])/self.stride/np.arange(1,n+1)[:,None]
            x = np.stack((gap,np.broadcast_to(v,gap.shape),recent[:,1],recent[:,2]),axis=1)
            issued = recent[:,3]
            a,b,c = (np.einsum('ni,nij->nj',theta[:n],x) for theta in (self.old,self.quick,self.target))
            norm = np.sum(a*a+b*b+issued*issued,axis=1)+1.e-8
            self.num[:n] += ((b-a)*(issued-a)).sum(axis=1)/norm
            self.den[:n] += np.square(b-a).sum(axis=1)/norm
            self.trace.append([float(self.w[:n].mean()),n,*[float(np.square(k-issued).sum()) for k in (a,b,c)]])
        before = p.n
        p.observe(q,ref,True)
        self.n += p.n-before
        self.state = p.state
        self.quick = parameters(p)
        self.combine()

    def record(self,u):
        self.fast.record(u)


def transform(survey,role,make,*args):
    if role not in ROLES:
        raise ValueError(role)
    mode = dict(frozen='frozen',empty='cold').get(role,'online')
    step = prior.transform(survey,mode,make,*args)
    p = step.__self__.player
    drive.install(p,.1)
    if role=='rapid':
        local.temporary(p.model,'diagonal')
    if role in ('mix','opposite'):
        p.model = Mix(p.model,role=='opposite')
    return base.Mask(step).step


def run(i):
    with patch.object(runner,'condition',panel.condition):
        runner.run(i,ROOT,ROLES,transform,tuple(Path(m.__file__) for m in (drive,local,panel))+(Path(__file__),))


if __name__=='__main__':
    run(int(sys.argv[1]))
