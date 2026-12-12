"""Does local success memory know when a newly demonstrated right stroke helps?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt901_right_retention as C, tt848_lateral_consensus as M
from .tt4_transfer_trial import _read,_write,_hash

G,N,R = C.G,C.G.X,C.G.R
W = R.W
ROOT = Path('artifacts/tt907_right_choice')
PLAN = ROOT/'protocol.json'


def prior_files():
    return ([M.path(n,i,'trio') for n in range(4) for i in M.indices(4)]+
            [R.ROOT/f'trio-{i:02}.json.gz' for i in range(12)])


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (C,G,M,N,W,R,W.B)]
    files += [Path(__file__),C.PLAN,C.ROOT/'summary.json',M.PLAN,R.PLAN,N.PLAN,N.ROOT/'summary.json']
    files += prior_files()+[N.ROOT/f for f in _read(N.ROOT/'summary.json')['files']]
    pins = _read(C.PLAN)['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,
        method='Separate skill selection from acquiring the right drive. '
        'TT823 Gaussian local Beta(2,1) success rates at the first right '
        'cue, old on ties. Learn from actual TT848 and TT874 unassisted '
        'ordinary right outcomes, then paired TT897 insertions and originals. '
        'Remove all evidence with the query launch id. Compare paired '
        'evidence alone and full memory. Score frozen choices using TT901 '
        'nominal records from TT872, TT865 and TT899. TT894 is training only. '
        'The TT893 drives themselves are fixed. Historical grades known.',
        gate='Require full memory to preserve ordinary nominal wins with '
        '<=1 lost, zero opening loss and nonnegative change, and at least '
        'two net saves over base in TT899 with <=1 loss. Compare TT848 '
        'and TT888 separately, advance only a passing combination. '
        'Require more pooled wins than paired alone for prior advantage.'))


def previous():
    for f in prior_files():
        z = _read(f)
        for pt in z.get('live',z).get('points',[z.get('point')]):
            for w,c in zip(pt['windows'],pt['credit'],strict=True):
                e = c['eligibility']
                x = w['ticks'][0]['x']
                if e and not e.get('slow') and R.right(x):
                    yield pt['card']['id'],W.key(x),0,int(c['legal'])


def paired():
    for f,h in _read(N.ROOT/'summary.json')['files'].items():
        assert _hash(N.ROOT/f)==h
        for r in _read(N.ROOT/f)['rows']:
            c = r['case']
            pt = _read(N.B.source(c['parent']))['point']
            x = pt['windows'][c['leg']]['ticks'][0]['x']
            assert R.right(x)
            for j,i in enumerate([0,3]):
                yield pt['card']['id'],W.key(x),j,int(r['legal'][i])


def rate(history,idx,key):
    counts = np.array([[1.,2.],[1.,2.]])
    for launch,k,i,y in history:
        if launch==idx:
            continue
        delta = key-k
        counts[i,y] += np.exp(-.5*(delta@delta))
    return (counts[:,1]/counts.sum(axis=1)).tolist()


def evaluate(rows,b,j):
    delta,lost,opening,used = 0,0,0,0
    for r in rows:
        p,q = r['rate'][j]
        if q<=p:
            continue
        used += 1
        a,c = r['legal'][b:b+2]
        delta += c-a
        lost += int(a and not c)
        opening += int(a and not c and r['first'])
    return dict(used=used,delta=delta,lost=lost,opening=opening)


def stats(rows):
    result = {}
    for b in (0,2):
        scores = [[evaluate([r for r in rows if (r['n']==3)==g],b,j)
                   for g in (False,True)] for j in (0,1)]
        a,c = scores[1]
        ok = (a['lost']<=1 and not a['opening'] and a['delta']>=0 and
              c['delta']>=2 and c['lost']<=1)
        prior = a['delta']+c['delta']>sum(v['delta'] for v in scores[0])
        result[C.ROLES[b]] = dict(paired=scores[0],full=scores[1],advance=ok,prior=prior)
    return result


def run():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    now = process_time()
    full,match = list(previous()),list(paired())
    assert len(match)==34
    p = _read(C.PLAN)
    rows = []
    last = None
    for (r,h),v in zip(C.stream(p),_read(C.ROOT/'summary.json')['rows'],strict=True):
        assert all(r[k]==v[k] for k in r)
        n,i = r['n'],r['i']
        if n==2:
            continue
        if last!=(n,i):
            last = n,i
            f = Path(p['groups'][n][i])
            z = C.archive.source(f) if n==1 else _read(f)
        idx = z.get('points',[z.get('point')])[r['j']]['card']['id']
        key = W.key(h[14]['x'])
        rows.append(dict(r,idx=idx,legal=[int(g[1]) for g in v['grades']],
                         rate=[rate(lessons,idx,key) for lessons in (match,full+match)]))
    s = stats(rows)
    print(len(full),len(rows),s)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),earlier=len(full),matched=len(match),
        rows=rows,stats=s,cpu=process_time()-now))


if __name__=='__main__':
    globals()[sys.argv[1]]()
