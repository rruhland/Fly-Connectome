"""CL570. Learn a tool/ball response from the first camera-visible reversal."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import passive_start as base, aligned_hold as hold
from .passive_start import source,job,study,prior

ROOT = Path('artifacts/cl570_passive_loss')
DAMPING = (.55,1.65)


def condition(i):
    if i not in range(8):
        raise ValueError(i)
    d,r = divmod(i,4)
    h,k = divmod(r,2)
    side = 2*k-1
    cfg = dict(damping=DAMPING[d],gain=(.965,.932)[h],delay_steps=(2,4)[h],
               paddle_mass=(1.165,1.206)[h],drag=(.955,1.09)[h],friction=(1.07,.87)[h])
    release = ((side*.004,-side*.002,(.254,.247)[h]),(-side*.026,side*.015,(.015,-.018)[h]))
    return ('high','shifted')[h],side*(.94,1.13)[h],(release,(cfg,2))


def ratio(pre,post):
    # The common delivery delay cancels in the differences.
    def fit(seq):
        t = np.array([i-post[0][0] for i,z in seq])/60.
        z = np.array([z for i,z in seq])+4.905*t*t
        return np.linalg.lstsq(np.column_stack((t,np.ones(len(t)))),z,rcond=None)[0]
    if len(pre)<3 or len(post)<3:
        return None
    v,p = fit(pre[-5:])
    w,q = fit(post[:3])
    if w-v<1.2:
        return None
    dt = (p-q)/(w-v)
    a,b = -v+9.81*dt,w-9.81*dt
    if not -.1<=dt<=0 or min(a,b)<.5:
        return None
    return float(np.clip(b/a,.45,1.))


class Read:
    def __init__(self):
        self.pre,self.post = [],[]
        self.down = False
        self.first = self.written = self.value = None

    def step(self,t,x):
        if x is None or self.written is not None:
            return
        if self.first is None:
            if self.down and x[5]>.6:
                self.first = t
            self.down |= bool(x[5]<-.6)
        if self.first is None:
            self.pre.append((t,x[2]))
        else:
            self.post.append((t,x[2]))
            if len(self.post)==3:
                self.written = t
                self.value = ratio(self.pre[:-1],self.post)


def run(i,folder=ROOT,roles=('aligned',),transform=hold.transform,extra=()):
    launch = job.run
    def compare(k,folder,roles_,fn,deps):
        files = [Path(m.__file__) for m in (base,hold,prior,prior.fit)]
        return launch(k%4,folder,roles,fn,(*deps,*files,Path(__file__),*extra))
    with patch.object(job,'run',compare),patch.multiple(source,ROOT=folder,transform=transform,condition=condition):
        source.run(i)


if __name__=='__main__':
    s = int(sys.argv[1])
    for i in (s,s+4):
        run(i)
