"""CL1772. Evaluate the two learned rates once on later films."""
import json
from pathlib import Path

import numpy as np

from . import landing_gain as fit
from .landing_gain import ROOT, pair, common, src

ACTORS = ['prior','center','score','erase_center','erase_score','reflect_center','reflect_score',
          'prior_fixed','center_fixed','score_fixed']


def load():
    files = [*fit.inputs(),Path(__file__)]
    bank = [np.zeros(fit.SHAPE)]
    for mode in fit.MODES:
        p = ROOT/f'{mode}.json'
        m = json.loads(p.read_bytes())
        assert src.pins(list(map(Path,m['pins'])))==m['pins']
        files.append(p)
        bank.append(np.array(m['w']))
    return files,np.array(bank)


def check(sample,bank,play,sim):
    e,state,tape,panel,old = sample
    p, = e['p']
    x = fit.fit.baseline(e)
    b,z = fit.basis(e),fit.projection(e['frames'])
    features = fit.apply(e,x,b,z,bank[[0,1,2,1,2,1,2]],[1,1,1,0,0,-1,-1])
    u,q = play(p,e,features,np.repeat(state[None],7,axis=0))
    v,w = play(p,e,features[:3],np.repeat(state[None],3,axis=0),learning='fixed')
    np.testing.assert_array_equal(u[0],tape)
    np.testing.assert_array_equal(v[0,:,1:4],old['fixed']['pitch'][0])
    first = np.flatnonzero(z)
    at = (e['r']['start']+first[0]) if len(first) else len(tape)
    for a in (1,2):
        np.testing.assert_array_equal(u[a,:at],u[a+2,:at])
        np.testing.assert_array_equal(u[a,:at],u[a+4,:at])
    u,q = np.vstack((u,v)),np.vstack((q,w))
    common.validate(e,u)
    n,h = common.grade(sim,e,u)
    if len(x):
        turns,issued,tail = common.base.motion.motion(e,q,u)[1:]
    else:
        turns,issued,tail = [np.zeros(len(u))]*3
    h0 = sim(p,u,e['setup'])
    for k in (0,1):
        np.testing.assert_array_equal(n[:,k*7],np.array(old[('active','fixed')[k]]['phases'])[:,0])
    return dict(seed=e['r']['seed'],panel=panel,offer=e['r']['offer'],group=e['r']['group'],
                onset=int(at),projection=float(z[-1]) if len(z) else 0.,hits=n[6],high=h[6],
                floor=n.min(0),strong=h.min(0),phases=n,high_phases=h,
                turns=turns,issued=issued,tail=tail,contact=h0[:,1:4,:],pitch=u[:,:,1:4].astype(int))


def summary(rows):
    def get(key):
        return np.array([r[key] for r in rows])
    n = get('hits')
    delta = n-n[:,:1]
    by = {}
    for i,r in enumerate(rows):
        k = str(r['panel'])+'_'+str(r['group'])
        by[k] = by.get(k,0)+delta[i]
    return dict(n=len(rows),openings=(n>0).sum(0),pairs=(n>=2).sum(0),triples=(n>=3).sum(0),
                lost=((n==0)&(n[:,:1]>0)).sum(0),gained=delta.clip(min=0).sum(0),
                displaced=(-delta).clip(min=0).sum(0),peak=get('tail').max(0),
                omit=delta.sum(0)-np.stack(list(by.values())).max(0),groups=by,
                **{k:get(k).sum(0) for k in ('hits','high','floor','strong','turns','issued')})


def main():
    files,bank = load()
    with pair.runtime() as (play,sim):
        rows = [check(e,bank,play,sim) for e in fit.cases(files,False)]
    assert len(rows)==88
    stats = {k:summary(r) for k,r in [('all',rows), ('new',rows[48:]),
             ('first',[r for r in rows if not r['offer']])]}
    common.write(ROOT,dict(rows=rows,actors=ACTORS,stats=stats),files)


if __name__=='__main__':
    main()
