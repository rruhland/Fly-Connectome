"""Check preservation and robustness of direct low-shot aiming."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2301_learn_alignment as T
from .tt4_transfer_trial import _read,_write,_hash

R,P,B = T.R,T.P,T.B
ROOT = T.ROOT


def report():
    assert all(_hash(Path(f))==h for f,h in _read(T.PLAN)['pins'].items())
    assert R.report()==_read(R.ROOT/'summary.json')
    with np.load(R.DATA) as f,np.load(T.DATA) as g,np.load(P.ROOT/'carry.npz') as v:
        d,r = dict(f),dict(g)
        height,groups = v['height'],v['groups']
    for k in ('motion','approach','legal','exit'):
        np.testing.assert_allclose(r[k][:,0],d['initial_'+k],atol=1.e-10)
    np.testing.assert_allclose(T.corrections(d,height),r['delta'],atol=1.e-11)
    # Independently check that single-row policy evaluation uses no test batch statistics.
    model = T.train(d,height,'aligned')
    for i in range(T.N,len(groups)):
        args = [a[i:i+1] for a in (d['x'],d['pose'],d['eta'],height)]
        np.testing.assert_allclose(T.direct(*args,model)[0],r['delta'][i,1],atol=1.e-11)
    y = r['legal'].astype(bool)
    assert not np.any(r['shifts']&~y[:,:2,None])
    f = B.features(r['approach'],r['motion'])
    out = {}
    for j,label in enumerate(('train','later','challenge')):
        mask = groups==j
        orig = y[mask,0]
        out[label] = {}
        for k,name in enumerate(T.ROLES):
            won = y[mask,k]
            fs = {key:arr[mask,k] for key,arr in f.items()}
            desc = {q:[int((won&fs[q]).sum()),int(fs[q].sum())] for q in ('face','rim','back','miss')}
            assert sum(v[1] for v in desc.values())==len(won)
            out[label][name] = dict(**desc,paid=int(won.sum()),saved=int((won&~orig).sum()),
                lost=int((~won&orig).sum()),robust=int(r['shifts'][mask,k].all(1).sum()) if k<2 else None,
                ids=np.flatnonzero(mask&y[:,k]).tolist())
    g,h = out['later'],out['challenge']
    passed = (g['aligned']['paid']>=g['prior']['paid']+3 and
              g['aligned']['face'][1]>=g['prior']['face'][1]+3 and
              h['aligned']['paid']>h['prior']['paid'] and
              all(t['aligned']['robust']>=t['prior']['robust'] for t in (g,h)))
    context = all(g['aligned']['paid']>g[k]['paid'] for k in ('uniform','unpaired'))
    protect = (g['aligned']['lost']<g['failures']['lost'] and
               g['aligned']['paid']>=g['failures']['paid'])
    return dict(plan=_hash(T.PLAN),data=_hash(T.DATA),audit=_hash(Path(__file__)),groups=out,
                passed=passed,context=context,protect=protect)


if __name__=='__main__':
    s = report()
    _write(ROOT/'summary.json',s)
    for k,g in s['groups'].items():
        print(k,{n:[v['paid'],v['face'],v['saved'],v['lost'],v['robust']] for n,v in g.items()})
    print(s['passed'],s['context'],s['protect'])
