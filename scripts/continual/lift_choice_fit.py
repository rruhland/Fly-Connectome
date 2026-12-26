"""CL1335. Learn a state-dependent allocation of effort to successive contacts."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from . import follow_energy as fit

ROOT = Path('artifacts/cl1335_lift_choice')
MODEL = ROOT/'fit.json'
direct = fit.change


def allocation(w,h,ratio,incoming):
    a = np.clip((ratio-.61)/.09,-2.,2.)
    f = np.clip((incoming-2.1)/.35,-2.,2.)
    t = np.tanh(h/3)
    return 1/(1+np.exp(-np.clip(w@np.array([1.,a,f,t,t*a,t*f]),-35,35)))


def make(motor):
    one,pair = (np.array(motor[k])[None] for k in ('one','pair'))
    def act(w,h,ratio,incoming,*x):
        a = allocation(w,h,ratio,incoming)[:,None]
        l,r = [direct(m,h,ratio,incoming,*x) for m in (one,pair)]
        return np.floor(l+a*(r-l)+.5)
    return act


def main():
    start = process_time()
    rows = fit.practice()
    m = json.loads(fit.MODEL.read_text())
    rng = np.random.default_rng(133500)
    mean = np.array([0.,3.,0.,0.,0.,0.])
    scale = np.array([2.,2.,2.,2.,2.,2.])
    top = mean.copy()
    bank = [np.array([z,0.,0.,0.,0.,0.]) for z in (-30,30)]
    with fit.early.data.fork.runtime() as test,patch.object(fit,'change',make(m['best'])):
        for _ in range(14):
            w = mean+scale*rng.normal(size=(48,6))
            w[0],w[1] = mean,top
            examples = [fit.sample(r,rng) for r in rows]
            y,n = fit.evaluate(test,w,examples,True)
            elite = np.argsort(-y,kind='stable')[:7]
            top = w[elite[0]]
            mean = .3*mean+.7*w[elite].mean(axis=0)
            scale = np.maximum(.16,.4*scale+.6*w[elite].std(axis=0))
            bank.extend([mean,top])
        y,n = fit.evaluate(test,np.asarray(bank),[fit.sample(r,rng) for _ in range(6) for r in rows],True)
        j = int(y.argmax())
    files = {Path(__file__),ROOT/'PROTOCOL.md',fit.MODEL,*(Path(p) for p in m['pins'])}
    d = dict(motor=m['best'],w=bank[j].tolist(),index=j,score=y.tolist(),wins=n.tolist(),cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    MODEL.write_text(json.dumps(d,allow_nan=False)+'\n')
    print(n[:2],j,n[j],bank[j],d['cpu'])


if __name__=='__main__':
    main()
