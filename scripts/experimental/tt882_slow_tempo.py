"""Transfer the pace of a slow stroke while preserving the drive at crossing."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt860_slow_recall as V, tt880_adaptive_envelope as E
from .tt4_transfer_trial import _read,_write,_hash

D,J,L,X = E.D,V.D.J,E.L,V.X
ROOT = Path('artifacts/tt882_slow_tempo')
PLAN = ROOT/'protocol.json'


def sources():
    for n in range(4):
        for i in X.M.indices(4):
            yield 848,X.M.path(n,i,'trio'),None
    for n in range(2):
        for i in range(12):
            yield 850,X.path(n,i,'trio'),None
    p = _read(D.PLAN)
    for n in range(4):
        for i in D.INDICES:
            yield 865,D.path(n,i),Path(p['groups'][n][i])
    for i in range(12):
        yield 856,V.source(i),None


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (V,V.D,V.L,J,L,L.U.E,D,X,X.M)]
    files += [Path(__file__),D.PLAN,X.PLAN,V.PLAN,J.PLAN,J.ROOT/'summary.json',L.U.E.F.CPP]
    files += [J.path(i) for i in range(17)]+[f for n,a,b in sources() for f in (a,b) if f]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='For each TT765 teacher success, reconstruct TT766 release on '
        'the teacher camera and encoder history. Regress difference between '
        'taught and predicted drives on local pace derivative about projected '
        'crossing, pooling valid commands. One scalar. Preserve preparation, '
        'release and encoder feedback. Evaluate base, fitted pace and reverse '
        'in rehearsal from actual public release for every slow activation of '
        'TT848, TT850, TT865 and TT856. Earlier inspection found clustered '
        'short faults on slow activations. No new starts or planning in play.',
        gate='Proceed only for >=3 real baseline misses recovered also missed '
        'in rehearsal across >=2 sources, zero lost wins, TT856 no decline, '
        'ahead of reverse. Stop on failure without changing pace.'))


def warp(d,p,a):
    j = np.arange(10)
    t = np.clip(p+(1.+a)*(j-p),0.,9.)
    i = np.minimum(8,t.astype(int))
    return d[i]+(t-i)[:,None]*(d[i+1]-d[i])


def release(m,h):
    for j,v in enumerate(h[14:35]):
        x = v['x']
        if j>=10 and x is not None and x[4]<-.85 and (V.D.remaining(x)<=6.5 or j>=20):
            q,prev,ref = map(np.asarray,(v['q'],h[13+j]['q'],v['ref']))
            return j,V.D.remaining(x),m.finish(x,q,prev,ref)
    raise ValueError('No visible release')


def fit(m):
    data = []
    for i in range(17):
        z = _read(J.path(i))
        if not z['replay']['legal']:
            continue
        h = z['history']
        j,p,d = release(m,h)
        taught = []
        for t,u in enumerate(z['tape'][j:j+10],j):
            v = h[14+t]
            body = D.W.B.B.F.B.body(v['q'],h[13+t]['q'],v['ref'])
            taught.append(np.array(u[:5])+m.actor.gain@body)
        n = len(taught)
        u = (np.arange(10)-p)[:,None]*np.gradient(d,axis=0)
        data.append(dict(i=i,n=n,j=j,p=float(p),cross=float((u[:n]*(np.stack(taught)-d[:n])).sum()),
                         norm=float((u[:n]**2).sum())))
    assert len(data)==15
    return sum(r['cross'] for r in data)/sum(r['norm'] for r in data),data


def trials(m,a):
    for source,f,old in sources():
        z = _read(f)
        if source==856:
            points = [z['point']]
        elif source==865:
            points = (z['physical'] or _read(old))['points']
        else:
            points = z.get('live',z)['points']
        for j,pt in enumerate(points):
            for k,w,c in V.slow(pt):
                h = w['pre']+w['ticks']
                t,p,d = release(m,h)
                assert c['eligibility']['release']==t
                for b,v in enumerate(w['ticks'][t:t+10]):
                    if v['x'] is not None and v['x'][4]>.85:
                        break
                    body = map(np.asarray,(v['q'],h[13+t+b]['q'],v['ref']))
                    assert m.actor.act('optical',d[b],*body,m.limits).tolist()==pt['actions'][w['t']+t+b]
                drives = np.stack([d,warp(d,p,a),warp(d,p,-a)])
                scores = L.grade((h[t-10:t+15],drives))[0]
                yield dict(panel=source,file=str(f),j=j,k=k,t=t,p=float(p),paid=c['legal'],
                           lateral=pt['card'].get('exposure')=='lateral',first=k==0 and not pt['opening_count'],
                           grades=scores)


def run():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    start = process_time()
    m = X.M.Motor()
    a,data = fit(m)
    print(a,flush=True)
    L.U.E.F.compiled()
    L.U.init()
    rows = list(trials(m,a))
    s = E.R.stats(rows)
    by = {str(n):E.R.stats([r for r in rows if r['panel']==n]) for n in (848,850,865,856)
          if any(r['panel']==n for r in rows)}
    saved = [r for r in rows if not r['paid'] and not r['grades'][0][1] and r['grades'][1][1]]
    ok = bool(len(saved)>=3 and len({r['panel'] for r in saved})>=2 and not s['lost'][1]
              and by['856']['legal'][1]>=by['856']['legal'][0] and s['legal'][1]>s['legal'][2])
    print(s,by,len(saved),ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),fit=data,tempo=a,rows=rows,stats=s,
        panels=by,rescued=len(saved),advance=ok,cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
