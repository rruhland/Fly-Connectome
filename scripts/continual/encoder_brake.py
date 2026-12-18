"""CL502. Use the observed joint speed to anticipate reversal delay."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import rate_overflow as prior
from .rate_overflow import worker

ROOT = Path('artifacts/cl502_encoder_brake')
ROLES = ('original','measured','lead','command','reverse')


def brake(original,at,debt,q,ref,stride):
    k,stop = at//2,at-4
    if k<4 or k>=stop or at>len(original) or q.shape!=(5,5):
        raise ValueError('Invalid braking interval')
    speed = np.median(np.diff(q,axis=0),axis=0)
    direction = np.sign(debt)
    terminal = original[at-2:at].mean(0)*stride
    applies = (np.abs(debt)>[.2,np.inf,np.inf,1.,np.inf]) & (terminal*direction<0) & (speed*direction>0)
    dest = ref+stride*original[k:at].sum(0)
    def adjust(v,lead=0,sign=1):
        target = q[-1]+(at-k)*v+lead*terminal
        excess = direction*np.maximum(0.,(dest-target)*direction)
        u = original.copy()
        u[k:stop] -= sign*applies*excess/(stride*(stop-k))
        return np.clip(u,-.8,.8)
    return np.stack([original,adjust(speed),adjust(speed,2),adjust(original[k-4:k].mean(0)*stride),
                     adjust(speed,sign=-1)])


def options(train,original,p,t,r,stride):
    query = np.r_[r['choice']['f'],r['choice']['key']]
    at = round(r['clock'])
    _,debt,flag = prior.overflow(prior.raw(*train,query),at)
    if not flag or t<4 or not all(x is not None and x[4]<-.85 for _,x,*_ in p['obs'][t-4:t+1]):
        return np.repeat(original[None],len(ROLES),axis=0)
    i = t+at//2
    q = np.array([row[2][:5] for row in p['obs'][i-4:i+1]])
    ref = np.asarray(p['obs'][i][3][:5])
    return brake(original,at,debt,q,ref,stride)


def run(slot):
    write = worker._write
    train = worker.training(set())
    def generate(u,player,p,t,r):
        return options(train,u,p,t,r,player.limits[0,:5])
    def save(path,data):
        for f in (Path(__file__),Path(prior.__file__)):
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = worker.digest(f)
        write(path,data)
    with patch.object(worker,'_write',save):
        worker.run(slot,ROOT,generate)


if __name__=='__main__':
    run(int(sys.argv[1]))
