"""Sequentially aggregate motor adjustments by paired public practice outcomes."""
from pathlib import Path
from time import process_time
from multiprocessing import get_context
import sys

import numpy as np
from . import tt724_opening_lessons as T
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt726_safe_mixture')
PLAN = ROOT/'protocol.json'
ROLES = ('drive','carry','reset','frozen','positive','reverse')


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    T.check()
    src = T.ROOT/'summary.json'
    assert _read(src)['advance']
    files = [Path(__file__),Path(T.__file__),T.PLAN,src,Path(T.U.__file__)]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Sequential practice on TT724. We saw similar signs for paired improvements and '
        'different winners on the two panels. Use exponential weights over 17 movements with '
        'one unit per paired gain over ordinary and two units lost per regression. Start with '
        'equal weights. Issue one convex average of the rate changes before seeing the teaching '
        'results on each receipt. Rehearse this actual movement in TT670. Then expose the paired '
        'nominal awards on this one approach. Compare memory carried into the later 48 approaches '
        'against reset, frozen, positive-gains only and opposite. Measure retention of earlier '
        'openings and freeze after both stages. Causal practice only. Both panels historical and '
        'inspected, so all results need independent replication.',
        gate='On second 48 require carry to gain >=3 net with <=2 losses, beat reverse, '
        'and lose <=2 earlier total returns at final retest. For acquired skill require first 24 '
        'of second panel above reset, full second panel above positive-only. For a distinct '
        'frozen replication require the endpoint to gain >=3 net with <=2 losses on EACH 48. '
        'Report all controls. No deployed use of paired grades.'))


def check():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    return _read(T.ROOT/'summary.json')['tables']


class Mixture:
    def __init__(self):
        self.credit = np.zeros(17)

    def adjustment(self):
        w = np.exp(self.credit-self.credit.max())
        return np.einsum('i,ijk->jk',(w[1:9]-w[9:])/w.sum(),T.U.probes()[:8])

    def learn(self,y,positive=False):
        gain = np.array(y,float)-float(y[0])
        self.credit += np.where(gain>0,gain,0. if positive else 2.*gain)


def course(grades):
    carry,reset,plus = Mixture(),Mixture(),Mixture()
    zero = carry.adjustment()
    choices = []
    for i,z in enumerate(grades):
        if i==48:
            earlier = carry.adjustment()
            reset = Mixture()
        w = carry.adjustment()
        choices.append(np.stack([zero,w,reset.adjustment(),zero if i<48 else earlier,
                                 plus.adjustment(),-w]))
        carry.learn(z)
        reset.learn(z)
        plus.learn(z,True)
    return np.stack(choices),earlier,carry.adjustment(),carry.credit


def trial(pair):
    row,actions = pair
    start = process_time()
    y = T.evaluate(row['h'],np.array(row['commands']),actions,T.U.actor)
    return y,process_time()-start


def stats(z):
    legal = z[:,:,1].astype(bool)
    return dict(legal=legal.sum(0).tolist(),saves=(legal&~legal[:,:1]).sum(0).tolist(),
                losses=(~legal&legal[:,:1]).sum(0).tolist(),deep=(z[:,:,2]>=1.).sum(0).tolist())


def run():
    panels = check()
    data = [r for k in T.PANELS for r in T.material(k)]
    table = [v for k in T.PANELS for v in panels[k]]
    assert [v['arrival'] for v in table]==[v['arrival'] for v in data]
    z = np.array([v['grades'] for v in table])
    choices,a,b,credit = course(z[:,:,1])
    T.E.F.compiled()
    with get_context('fork').Pool(4,initializer=T.U.init) as pool:
        runs = pool.map(trial,[(r,np.concatenate([c,np.stack([a,b])])) for r,c in zip(data,choices,strict=True)],chunksize=2)
    grades = np.array([v for v,_ in runs])
    np.testing.assert_allclose(z[:,0],grades[:,0],atol=1.e-9,rtol=0.)
    p,q,first = [stats(t) for t in (grades[:48],grades[48:],grades[48:72])]
    def safe(s,j):
        return s['legal'][j]>=s['legal'][0]+3 and s['losses'][j]<=2
    online = safe(q,1) and q['legal'][1]>q['legal'][5] and p['legal'][7]>=p['legal'][6]-2
    acquired = first['legal'][1]>first['legal'][2] and q['legal'][1]>q['legal'][4]
    replicate = safe(p,7) and safe(q,7)
    result = dict(earlier=p,later=q,first=first,online=online,acquired=acquired,replicate=replicate,
                  cpu=sum(v for _,v in runs))
    print(result)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=(*ROLES,'initial_fit','final_fit'),
           results=result,credit=credit.tolist(),early=a.tolist(),final=b.tolist(),grades=grades.tolist()))


if __name__=='__main__':
    design() if sys.argv[1]=='design' else run()
