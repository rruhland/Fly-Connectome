"""Test optically aligned low-shot movements and corrections on other historical panels."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import tt831_low_coach as U, tt818_landing_response as D
from .tt4_transfer_trial import _read,_write,_hash

L,W = U.L,D.W
B = L.V.W.B.B
ROOT = Path('artifacts/tt832_low_transfer')
PLAN = ROOT/'protocol.json'


def original(m,h):
    a,b = h[-2:]
    x = b['x']
    return m.readout(D.D.C.Memory('carry'),x,b['q'],a['q'],b['ref'],m.policy.read(10,x)[0][10:])


class Low(D.D.Motor):
    def __init__(self):
        super().__init__()
        bank = []
        for c in sorted(sum(_read(U.PLAN)['jobs'],[]),key=lambda c:c['idx']):
            r = _read(U.path(c))
            if not r['replay']['legal']:
                continue
            h = r['history']
            d,_ = original(self,h[:25])
            y = d.copy()
            for j,u in enumerate(r['tape'][:10]):
                v = h[24+j]
                y[j] = u[:5]+self.actor.gain@B.F.B.body(v['q'],h[23+j]['q'],v['ref'])
            bank.append((L.V.W.key(h[24]['x']),y,y-d))
        self.keys,self.target,self.delta = map(np.stack,zip(*bank,strict=True))

    def movements(self,x,d):
        diff = self.keys-L.V.W.key(x)
        dist = np.sum(diff*diff,axis=1)
        w = np.exp(-.5*(dist-dist.min()))
        w /= w.sum()
        sample = np.arange(10)+np.clip(2*diff[:,0:1],-2.5,2.5)
        def merge(drives):
            return np.einsum('i,ijk->jk',w,B.Q.sample(drives,sample))
        return merge(self.target),d+merge(self.delta)


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(U.ROOT/'summary.json')
    assert s['advance']
    files = [Path(v.__file__) for v in (U,L,L.V.W,D,D.D,W,W.V,W.V.N,B.F.B,B.Q)]
    files += [Path(__file__),U.PLAN,U.ROOT/'summary.json',L.PLAN,L.ROOT/'rows.json.gz']
    for c in sum(_read(U.PLAN)['jobs'],[]):
        assert s['files'][c['idx']]==_hash(U.path(c))
        files.append(U.path(c))
    sources = _read(L.PLAN)['sources']
    jobs = {}
    for v in _read(L.ROOT/'rows.json.gz'):
        if v['panel']<2 or v['target'] is None or v['target']>=L.CUT:
            continue
        i,j,k = v['i'],v['j'],v['k']
        f = Path(sources[v['panel']][i])
        p = _read(f)['points'][j]
        if p['opening_count']+k>=30:
            continue
        assert not p['credit'][k]['eligibility'].get('slow')
        files.append(f)
        key = (v['panel'],i,j)
        c = jobs.setdefault(key,dict(file=str(f),parent=24*v['panel']+i,point=j,legs=[]))
        c['legs'].append(k)
        c['cost'] = p['windows'][k]['t']+400*len(c['legs'])
    _write(PLAN,dict(jobs=W.V.assign(list(jobs.values())),pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='First 30 ordinary low approaches on remaining two rosters TT786 '
        'and TT811 in TT830. Historical outcomes and public projections inspected. '
        'At +10 use TT831 successes. TT822 optical key and phase alignment of '
        'either encoder-compensated commands or their difference from the old '
        'drive. Preserve old drive after teacher release. Signed native prefixes, '
        'verify all three suffixes from identical state. No test updates or planner.',
        gate='Try correction first then absolute. Need >=3 net gains, positive '
        'on each panel, <=1 loss and at least one opening saved. Stop this '
        'distillation if neither passes.'))
    print(sum(len(c['legs']) for c in jobs.values()),flush=True)


def branch(m,pt,k):
    a = W.S.M.WORLD[0][0]
    w = pt['windows'][k]
    c = pt['credit'][k]
    h = w['ticks'][9:11]
    x = h[-1]['x']
    assert L.view(x)[2]<L.CUT
    d,e = original(m,h)
    assert e=={k:v for k,v in c['eligibility'].items() if k!='clock'}
    case = dict(leg=k,arrival=W.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k]))
    state = W.O.save(a)
    results = [W.V.N.execute(case,state,h,block,m.actor,True) for block in (d,*m.movements(x,d))]
    W.O.load(a,state)
    n = min(len(w['ticks'])-10,len(results[0]['tape']))
    t = w['t']+10
    assert n>0 and results[0]['tape'][:n]==pt['actions'][t:t+n] and results[0]['legal']==c['legal']
    return dict(case,role='low',results=results,first=k+pt['opening_count']==0)


def report():
    p = W.check()
    rows,files = [],{}
    cpu = 0.
    for c in sum(p['jobs'],[]):
        f = ROOT/W.V.path(c).name
        files[f.name] = _hash(f)
        z = _read(f)
        assert z['source']==c and z['protocol']==_hash(PLAN) and c['legs']==[r['leg'] for r in z['rows']]
        cpu += z['cpu']
        rows.extend(dict(parent=c['parent'],first=r['first'],legal=[v['legal'] for v in r['results']])
                    for r in z['rows'])
    stats = L.V.W.stats
    pooled = stats(rows)
    panels = [stats([v for v in rows if v['parent']//24==j]) for j in (2,3)]
    opening = stats([v for v in rows if v['first']])
    def gate(i):
        return (pooled['gain'][i]-pooled['loss'][i]>=3 and pooled['loss'][i]<=1 and
                all(s['gain'][i]>s['loss'][i] for s in panels) and opening['gain'][i]>=1)
    choice = next((i for i in (2,1) if gate(i)),None)
    print(pooled,panels,opening,choice)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),pooled=pooled,panels=panels,opening=opening,
        choice=choice,rows=rows,files=files,cpu=cpu))


if __name__=='__main__':
    arg = sys.argv[1]
    with patch.multiple(W,ROOT=ROOT,PLAN=PLAN,branch=branch),patch.object(W.P,'Motor',Low):
        globals()[arg]() if arg in ('design','report') else W.run(int(arg))
