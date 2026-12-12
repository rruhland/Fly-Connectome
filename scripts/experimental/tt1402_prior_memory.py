"""Can earlier camera and body outcomes protect already learned shots?"""
from pathlib import Path
import sys
from functools import lru_cache
import numpy as np

from . import tt1401_mixed_audit as Q, tt1389_native_direction as V
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1402_prior_memory')
PLAN = ROOT/'protocol.json'
D = V.A.D
read = lru_cache(maxsize=12)(_read)


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    paths = [Path(__file__),Q.ROOT/'summary.json',Q.W.ROOT/'summary.json',
             D.ROOT/'summary.json',V.ROOT/'summary.json']
    training = []
    for n,role in [(905,'carry'),(994,'prior')]:
        files = sorted(ROOT.parent.glob(f'tt{n}_*/{role}-??.json.gz'))
        assert len(files)==(48 if n==905 else 24)
        paths.extend(files)
        training.extend(str(f) for f in files)
    for d in (Q,Q.W):
        paths.extend(Path(f) for f in _read(d.ROOT/'summary.json')['pins'] if f.endswith('.json.gz'))
    paths.extend(Path(r['f']) for r in _read(D.ROOT/'summary.json')['rows'])
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        training=training,method='After TT1400 losses check retention from archived '
        'TT905 and TT994 public legal awards and faults, plus the first seven '
        'original TT1303 failures. Nearest five by scaled six optical components '
        'and five joint positions at first decision, equal vote. Protect on '
        'majority success. Compare with paired native actions when both '
        'available. Exclude launch IDs. Historical isolated awards only. '
        'No target tuning or access to point number, current reward, leg or partner.',
        scale=[.10,.12,.07,.6,.55,.8,.3,.15,.15,.3,.35],
        gate='Protect all three TT1400 lost wins, retain both TT1397 saves and '
        'at least four of five TT1389 gains. Otherwise reject.'))


def key(w):
    tick = w['ticks'][0]
    return tick['x'][:6]+tick['q'][:5]


def load(r):
    return read(Path(r['f']))['points'][r['j']]['windows'][r['k']]


def training(p):
    for f in p['training']:
        g = read(Path(f))
        for pt in g['points']:
            for w,c in zip(pt['windows'],pt['credit'],strict=True):
                x = w['ticks'][0]['x']
                if x is not None and x[4]<-.85:
                    yield pt['card']['id'],key(w),c['legal']
    for r in read(D.ROOT/'summary.json')['rows'][:7]:
        yield r['launch'],key(load(r)),r['paid']


def pairs():
    for r,s in zip(read(D.ROOT/'summary.json')['rows'][7:],read(V.ROOT/'summary.json')['rows'],strict=True):
        assert r['launch']==s['launch']
        yield 1389,r['launch'],key(load(r)),r['paid'],s['live'][1]
    for n,m,src in [(1397,Q.W,Q.W.H),(1401,Q,Q.X.B)]:
        for r in read(m.ROOT/'summary.json')['rows']:
            v = r['first']
            if v and v['same'] and v.get('block',True):
                i = r.get('i',r.get('index'))
                pt = read(src.ROOT/f'prior-{i:02}.json.gz')['points'][v['j']]
                yield n,pt['card']['id'],key(pt['windows'][v['k']]),v['prior'],v['fixed']


def run():
    p = read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    ids,x,y = map(np.array,zip(*training(p)))
    rows = []
    for panel,launch,s,paid,fixed in pairs():
        dist = np.linalg.norm((x-s)/p['scale'],axis=1)
        dist[ids==launch] = np.inf
        near = np.argsort(dist,kind='stable')[:5]
        use = int(y[near].sum())<3
        rows.append(dict(panel=panel,launch=launch,prior=paid,fixed=fixed,
            wins=int(y[near].sum()),use=use,result=fixed if use else paid,
            distances=dist[near].tolist(),neighbors=ids[near].tolist()))
    stats = {}
    for panel in (1389,1397,1401):
        cases = [r for r in rows if r['panel']==panel]
        stats[panel] = dict(n=len(cases),prior=sum(r['prior'] for r in cases),
            fixed=sum(r['fixed'] for r in cases),chosen=sum(r['result'] for r in cases),
            saves=sum(r['result'] and not r['prior'] for r in cases),
            lost=sum(r['prior'] and not r['result'] for r in cases),use=sum(r['use'] for r in cases))
    ok = stats[1389]['saves']>=4 and stats[1397]['saves']==2 and stats[1401]['lost']==0
    print(len(ids),stats,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=stats,training=len(ids),passed=ok))


if __name__=='__main__':
    for action in sys.argv[1:]:
        globals()[action]()
