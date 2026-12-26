"""CL1206. Check every accepted and declined exchange from independent moments."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import count_exchange as run,moment_share_score as prior
from .count_exchange import ROOT
from .moment_share_score import moments,cost,issued,STEP


def expected(last,origin,w,history,h,a):
    m = moments(w,h)
    n = np.cross(*m)
    if abs(n).max()<1e-10:
        return a
    n /= abs(n).max()
    c = cost(w,history,a)
    left,right = [cost(w,history,a+s*n) for s in (-1,1)]
    gain = .5*(left-right)/(left+right-2*c)
    shift = n*np.clip(gain,-STEP,STEP)
    if max(shift)<=0 or min(shift)>=0:
        return a
    b = a.copy()
    b[np.argmin(shift)] -= STEP
    b[np.argmax(shift)] += STEP
    if not np.array_equal(issued(last,origin,b),last+b):
        return a
    loss = np.square((m@(a-b))/[.35,.016]).sum()
    return b if cost(w,history,b)<c*(1-loss) else a


def movements(r):
    origin = np.array(r['prefix']['origin'][1:4])
    last = origin
    history = np.zeros((3,8))
    for t in r['trace']:
        current = np.array(t['issued'][1:4])
        if (note:=t['readout']):
            w,h = np.array(note['weights']),note['h']
            ref = issued(last,origin,np.array(note['balance']['original']))
            a,b = ref-last,current-last
            assert np.array_equal(b,note['change'])
            assert np.array_equal(expected(last,origin,w,history,h,a),b)
            gain = cost(w,history,a)-cost(w,history,b)
            assert b.sum()==a.sum() and (np.array_equal(a,b) or gain>0)
            effect = abs(moments(w,h)@(a-b))
            yield dict(seed=r['seed'],i=t['i'],changed=bool(np.any(ref!=current)),pitch=effect[0],
                       rate=effect[1],raw=gain,delivered=gain)
        history[:,1:] = history[:,:-1].copy()
        history[:,0] = current-last
        last = current


def main():
    old = prior.base.save
    def save(root,files,*args):
        files.update({Path(__file__),Path(prior.run.__file__).with_name('moment_share.cjs'),
                      prior.ROOT.parent/'cl1205_moment_share/results.json'})
        return old(root,files,*args)
    with patch.multiple(prior,run=run,ROOT=ROOT,movements=movements),patch.object(prior.base,'save',save):
        prior.main()


if __name__=='__main__':
    main()
