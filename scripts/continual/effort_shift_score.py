"""CL1782. Check earlier timing changes and visual revisions separately."""
from pathlib import Path
import json

import numpy as np

from . import effort_shift as fit
from .effort_shift import study, ROOT, common, src, pair
from .rise_reserve_score import summary

ACTORS = ['prior','both','weak','all_both','all_weak','erase_both','erase_weak',
          'prior_fixed','both_fixed','weak_fixed']


def measure(e,state,tape,panel,w,play,sim):
    p, = e['p']
    x,b,m = fit.fit.baseline(e),fit.basis(e),fit.signal(e)
    full = fit.apply(x,b,m,w)
    erase = fit.apply(x,b,0*m,w)
    use = fit.choose(state)
    a = np.vstack((full[[0,1,2] if use else [0,0,0]],full[1:],erase[[1,2] if use else [0,0]]))
    u,q = play(p,e,a,np.repeat(state[None],len(a),axis=0))
    v,t = play(p,e,a[:3],np.repeat(state[None],3,axis=0),learning='fixed')
    np.testing.assert_array_equal(u[0],tape)
    np.testing.assert_array_equal(u[1:3,:e['cut']],u[5:7,:e['cut']])
    u,q = np.vstack((u,v)),np.vstack((q,t))
    d = study.stats(sim,e,p,u,q,[0,*range(-6,0),*range(1,7)])
    return dict(seed=e['r']['seed'],panel=panel,key=fit.first.key(state),level=p[109],
                use=bool(use),cut=e['cut'],pitch=u[:,:,1:4],**d)


def main():
    files = [*fit.inputs(),Path(__file__),Path(__file__).with_name('rise_reserve_score.py')]
    w = [np.zeros(fit.SHAPE)]
    for mode in fit.MODES:
        path = ROOT/f'{mode}.json'
        d = json.loads(path.read_bytes())
        assert src.pins(list(map(Path,d['pins'])))==d['pins']
        files.append(path)
        w.append(np.array(d['w']))
    with pair.runtime() as (play,sim):
        rows = [measure(*s,np.stack(w),play,sim) for s in study.films(files) if s[3] in (1750,1774)]
    stats = dict(all=summary(rows),weak=summary([r for r in rows if r['level']<.7]),
                 lively=summary([r for r in rows if r['level']>.7]))
    common.write(ROOT,dict(rows=rows,stats=stats,actors=ACTORS),files)


if __name__=='__main__':
    main()
