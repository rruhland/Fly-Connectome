"""Does the flight change learned from paired strokes transfer to modern motors?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt853_margin_credit as R
from .tt4_transfer_trial import _read,_write,_hash

V,H,M = R.V,R.H,R.M
E,J = M.E,M.J
ROOT = Path('artifacts/tt854_flight_effect')
PLAN = ROOT/'protocol.json'
ROLES = ('depth','score','density','learned')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert _read(R.ROOT/'summary.json')['advance']
    files = [Path(v.__file__) for v in (R,V,H,M,E,J,M.D,M.D.N)]
    files += [Path(__file__),V.PLAN,R.PLAN,E.PLAN,M.PLAN,M.W.L.PLAN,M.D.PLAN,
              M.ROOT/'pilot.json',E.ROOT/'pilot.json',M.D.ROOT/'summary.json',R.B.PLAN,
              R.ROOT/'summary.json',V.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Fit a single ridge slope between paired changes in TT852 '
        'observed outbound flight and TT853 predicted next radial margin. '
        'Average four common reply draws per root, never fit on later '
        'games. Modern historical first joint changes that both paid and '
        'both had a following offer. Compare TT806 vs TT788 on three decks, '
        'TT837 vs original on four and TT848 vs original. Deduplicate by '
        'actual incoming receipt. Estimate next offset on both actual public '
        'histories with common TT848 ordinary rule in rehearsal, assess actual '
        'next awards separately. No deployment claim. TT848 next awards seen.',
        gate='Require direction agreement >=65% with next offset, positive '
        'mean gain >=4 mm in both widths pooled individually and at least '
        '4 net actual wins by ranking with learned score. Beat early depth '
        'and TT852 frequency on continuous gain. Otherwise stop this slope.'))


def fit():
    cases = _read(R.ROOT/'summary.json')['rows']
    x,y = [],[]
    for r in cases:
        v = [_read(R.B.S.PAIRS/f"branch-{r['i']:02}-{m}-{r['j']}.json.gz") for m in R.B.S.MODES]
        a,b = sorted(v,key=lambda t:R.B.extract(t)['setup'])
        def cue(t):
            return V.optical((w['t'],w['x']) for w in t['public_suffix'])
        x.append(cue(b)-cue(a))
        y.append(1000*(r['values'][0][-1]-r['values'][1][-1]))
    a = np.array(x).reshape(-1,4,5).mean(1)
    b = np.array(y).reshape(-1,4).mean(1)
    return np.linalg.solve(a.T@a+np.eye(5),a.T@b)


def matches():
    src = _read(M.W.L.PLAN)['sources']
    decks = _read(M.D.PLAN)
    for n,name in enumerate(M.D.NAMES):
        for i in range(24):
            p = M.D.ROOT/f'{name}-{i:02}.json.gz'
            if not _read(p)['donor']:
                yield '806',n,i,p,Path(decks['origins'][name][i])
    for z in _read(E.ROOT/'pilot.json')['changes']:
        n,i = z['panel'],z['index']
        yield '837',n,i,E.path(n,i),Path(src[n][i])
    for n in range(4):
        for i in M.indices(4):
            yield '848',n,i,M.path(n,i,'trio'),M.path(n,i,'old')


def extract(m,model,beta,p,k):
    w,q = p['windows'][k:k+2]
    x = V.optical(w.get('outgoing',[]))
    if x is None or len(q['ticks'])<11 or any(z['x'] is None or z['x'][4]>=-.85 for z in q['ticks'][:11]):
        return
    packets = [v for _,v in w.get('outgoing',[]) if v[4]>.85 and v[1]>0]
    if not packets:
        return
    last = packets[-1]
    score = [x[0],last[1]-abs(last[0]),V.scores(model,x)[-1],x@beta]
    radius = R.trial(m,q['pre']+q['ticks'][:11])[1][-1]
    return score,radius*1000,p['credit'][k+1]['legal']


def collect(m,model,beta,files):
    seen = set()
    for name,n,i,fa,fb in matches():
        files.extend([fa,fb])
        a,b = _read(fa),_read(fb)
        if name in ('837','848'):
            a = a['live']
        if name=='848':
            if b['live']:
                b = b['live']
            else:
                src = Path(_read(M.W.L.PLAN)['sources'][n][i])
                assert _hash(src)==b['source']
                files.append(src)
                b = _read(src)
        change = H.pair(a,b)
        if not change or not all(change['paid']) or change['arrival'] in seen:
            continue
        j,k = change['j'],change['k']
        p,q = a['points'][j],b['points'][j]
        if min(len(p['credit']),len(q['credit']))<=k+1:
            continue
        u,v = extract(m,model,beta,p,k),extract(m,model,beta,q,k)
        if u is None or v is None:
            continue
        seen.add(change['arrival'])
        delta = np.sign(np.subtract(u[0],v[0]))
        yield dict(source=name,n=n,i=i,j=j,k=k,arrival=change['arrival'],width=p['card']['exposure'],
                   a=u,b=v,mm=((v[1]-u[1])*delta).tolist(),net=((int(u[2])-int(v[2]))*delta).tolist())


def stats(rows):
    mm = np.array([r['mm'] for r in rows])
    y = np.array([r['net'] for r in rows])
    return dict(n=len(rows),mm=mm.mean(0).tolist(),agree=(mm>0).mean(0).tolist(),net=y.sum(0).tolist())


def run():
    for f in (PLAN,M.W.L.PLAN,R.B.PLAN):
        assert all(_hash(Path(k))==v for k,v in _read(f)['pins'].items())
    R.U.E.F.compiled()
    R.U.init()
    t = process_time()
    beta = fit()
    print(beta,flush=True)
    files = []
    rows = list(collect(M.Motor(),V.train(),beta,files))
    s = stats(rows)
    widths = {k:stats([r for r in rows if r['width']==k]) for k in ('compact','lateral')}
    keep = (s['agree'][-1]>=.65 and s['net'][-1]>=4 and s['mm'][-1]>max(s['mm'][0],s['mm'][2])
            and all(v['mm'][-1]>=4 for v in widths.values()))
    print(s,widths,keep)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,stats=s,widths=widths,rows=rows,
           files={str(f):_hash(f) for f in files},beta=beta.tolist(),advance=keep,cpu=process_time()-t))


if __name__=='__main__':
    globals()[sys.argv[1]]()
