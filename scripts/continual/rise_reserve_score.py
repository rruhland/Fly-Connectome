"""CL1781. Reissue direct rates and isolate dependence on stored and new response."""
from pathlib import Path
import json

import numpy as np

from . import rise_reserve as fit
from .rise_reserve import study, ROOT, src, common, pair

ACTORS = ['prior','weak','both','no_key_weak','no_key_both','prior_fixed','weak_fixed','both_fixed']


def measure(e,state,tape,panel,w,play,sim):
    p, = e['p']
    x = fit.fit.baseline(e)
    k = fit.key(state)
    a = fit.apply(x,fit.basis(e),e['origin'],[0.,k,k,0.,0.],w[[0,1,2,1,2]])
    u,q = play(p,e,a,np.repeat(state[None],5,axis=0))
    v,b = play(p,e,a[:3],np.repeat(state[None],3,axis=0),learning='fixed')
    np.testing.assert_array_equal(u[0],tape)
    u,q = np.vstack((u,v)),np.vstack((q,b))
    d = study.stats(sim,e,p,u,q,[0,*range(-6,0),*range(1,7)])
    return dict(seed=e['r']['seed'],panel=panel,key=k,level=p[109],pitch=u[:,:,1:4],**d)


def summary(rows):
    a = lambda k:np.asarray([r[k] for r in rows])
    h,p = a('heights'),a('power')
    n = p[:,0]
    return dict(n=len(rows),power=n.sum(0),height=h[:,0].sum(0),high=a('high')[:,0].sum(0),
                open=(n>0).sum(0),pairs=(n>=2).sum(0),tall=(h[:,0]>=2).sum(0),
                reach=[(n>=j).sum(0) for j in (3,4,8)],median=np.median(n,0),
                added=(n>n[:,:1]).sum(0),lost=(n<n[:,:1]).sum(0),
                blank=((n==0)&(n[:,:1]>0)).sum(0),floor=p.min(1).sum(0),
                low=a('low')[:,:,:,1].min(1).mean(0),turn=a('turn').sum(0),issue=a('issue').sum(0))


def main():
    files = [*fit.inputs(),Path(__file__)]
    w = [np.zeros(fit.SHAPE)]
    for mode in fit.MODES:
        path = ROOT/f'{mode}.json'
        d = json.loads(path.read_bytes())
        assert src.pins(list(map(Path,d['pins'])))==d['pins']
        files.append(path)
        w.append(np.array(d['w']))
    with pair.runtime() as (play,sim):
        rows = [measure(*s,np.stack(w),play,sim) for s in study.films(files)]
    stats = dict(all=summary(rows),weak=summary([r for r in rows if r['level']<.7]),
                 lively=summary([r for r in rows if r['level']>.7]))
    common.write(ROOT,dict(rows=rows,stats=stats,actors=ACTORS),files)


if __name__=='__main__':
    main()
