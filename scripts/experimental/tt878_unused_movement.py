"""Intervene on each left attempt to separate movement quality from its use."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import tt877_growing_skill as G
from .tt4_transfer_trial import _read,_write,_hash

W = G.W
ROOT = Path('artifacts/tt878_unused_movement')
PLAN = ROOT/'protocol.json'


def source(i):
    return G.ROOT/f'prior-{i:02}.json.gz'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(v.__file__) for v in (G,W,W.O,W.L,W.P)]
    files += [Path(__file__),G.PLAN,G.ROOT/'summary.json']
    cases = []
    p = _read(G.PLAN)
    for i in range(len(p['cases'])):
        f = source(i)
        files.append(f)
        pt = _read(f)['point']
        for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
            if W.cue(w['ticks'][0]['x']):
                cases.append(dict(idx=len(cases),parent=i,leg=k,t=w['t'],paid=c['legal'],
                    route=c['eligibility']['route'],arrival=W.A.receipts.arrival(
                        pt['events'],pt['placements']['delivered'][k])))
    jobs = [[],[],[],[]]
    for c in sorted(cases,key=lambda c:-c['t']):
        min(jobs[2:],key=lambda q:sum(v['t']+250 for v in q)).append(c)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},jobs=jobs,
        method='All TT877 prior left cues, both wins and mistakes. Signed native '
        'prefix and seven TT875 recovery examples using TT822 from public '
        'sightings. Reissue every new suffix. Historical one-stroke diagnosis, '
        'no streak claims. TT877 rarely chose the new movement.',
        gate='If >=4 rescues and gains on both halves, there is capacity '
        'worth a selector test. If additionally <=1 loss and >=4 net '
        'gains, test substitution. Otherwise stop these demonstrations.'))
    print(len(cases),flush=True)


def report():
    rows = []
    for c in sorted(sum(W.check()['jobs'],[]),key=lambda v:v['idx']):
        f = W.path(c)
        z = _read(f)
        assert z['case']==c and z['protocol']==_hash(PLAN)
        assert z['replay']['commands']==W.digest_json(z['tape'])
        rows.append(dict(c,legal=[c['paid'],z['replay']['legal']],file=_hash(f),cpu=z['cpu']))
    s = W.stats(rows)
    halves = [W.stats([r for r in rows if r['parent']//6==i]) for i in range(2)]
    capacity = s['gain'][1]>=4 and all(h['gain'][1]>0 for h in halves)
    replace = capacity and s['loss'][1]<=1 and s['legal'][1]>=s['legal'][0]+4
    print(s,halves,capacity,replace)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,overall=s,halves=halves,
        capacity=capacity,replace=replace,cpu=sum(r['cpu'] for r in rows)))


if __name__=='__main__':
    arg = sys.argv[1]
    with patch.multiple(W,ROOT=ROOT,PLAN=PLAN,source=source,Wing=G.Bank):
        globals()[arg]() if arg in ('design','report') else W.run(int(arg))
