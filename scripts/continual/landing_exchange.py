"""CL1776. Cross the new and previous rate laws with all four camera histories."""
from pathlib import Path
import json

import numpy as np

from . import landing_play_score as check
from .landing_play_score import study, src, pair, common, fit
from . import landing_terms as terms

ROOT = Path('artifacts/cl1776_landing_exchange')
ACTORS = (*study.MODES,'no_response','erase_frozen')
BITS = [32,63,59,31,55,27]


def recipients(e,w):
    masks = np.array(BITS)[:,None]>>np.arange(5)&1
    return fit.apply(e,fit.fit.baseline(e),fit.basis(e),fit.projection(e['frames']),
                     w*masks[:,None,None,:])


def cross(i,owner,item,w,play,sim,files):
    path = study.ROOT/f'{owner}-{i}.json.gz'
    files.append(path)
    r, = pair.read(path)
    donor = item[owner]
    p = np.array(donor['film']['params'])
    state = check.old.audit.initial(r)['table']
    e = pair.example(i,r,p,owner)
    x = recipients(e,w)
    live,held = [0,1,2,4],[3,5]
    a,b = play(p,e,x[live],np.repeat(state[None],4,axis=0))
    c,d = play(p,e,x[held],np.repeat(state[None],2,axis=0),learning='fixed')
    order = np.argsort(live+held)
    u,q = np.vstack((a,c))[order],np.vstack((b,d))[order]
    j = ACTORS.index(owner)
    common.validate(e,u)
    np.testing.assert_array_equal(u[j],e['tape'])
    np.testing.assert_allclose(q[j],[t['measured'][1:4] for t in r['trace'][16:]],atol=1.e-8,rtol=0)
    n,h = common.grade(sim,e,u)
    np.testing.assert_array_equal(n[:,j],donor['phases'])
    np.testing.assert_array_equal(h[:,j],donor['high_phases'])
    hits = sim(p,u,e['setup'])
    np.testing.assert_allclose(hits[j,hits[j,:,3]>0,:5],np.array(e['r']['expected']).reshape(-1,5),
                               atol=1.e-7,rtol=0)
    changes = []
    for k in range(len(u)):
        first = next((t for t in range(len(u[k])) if np.any(u[k,t]!=u[1,t])),None)
        changes.append(None if first is None else dict(
            at=first,active=(u[1,first]-u[1,first-1]),other=(u[k,first]-u[k,first-1])))
    return dict(owner=owner,seed=r['seed'],first=changes,hits=n[6],high=h[6],
                floor=n.min(0),strong=h.min(0),phases=n,high_phases=h,contact=hits[:,1:4,:])


def main():
    files = [*study.inputs(),Path(check.__file__),Path(pair.__file__),ROOT/'PROTOCOL.md',
             Path(__file__),Path(terms.__file__)]
    w = np.array(json.loads(study.FIT.read_bytes())['w'])
    rows = []
    with pair.runtime() as (play,sim):
        for k in range(0,24,4):
            path = study.ROOT/f'check-{k}.json.gz'
            files.append(path)
            block = pair.read(path)
            assert src.pins(list(map(Path,block['pins'])))==block['pins']
            for item in block['rows']:
                i = item['seed']-study.FIRST
                rows.append([cross(i,owner,item,w,play,sim,files) for owner in study.MODES])
    stats = {key:np.array([[d[key] for d in row] for row in rows]).sum(0)
             for key in ('hits','high','floor','strong')}
    common.write(ROOT,dict(actors=ACTORS,owners=study.MODES,rows=rows,stats=stats),files)


if __name__=='__main__':
    main()
