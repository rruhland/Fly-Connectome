"""Revisit a contrast with earlier successes as the camera track evolves."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt884_handoff_survival as V, tt880_adaptive_envelope as A, tt779_rescue_phase as H
from .tt4_transfer_trial import _read,_write,_hash

B,E,D,U = V.B,V.E,A.D,H.U
ROOT = Path('artifacts/tt885_repair_contrast')
PLAN = ROOT/'protocol.json'
ROLES = ('old','onset','rolling','rotated')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists() and _read(V.ROOT/'summary.json')['advance']
    files = [Path(m.__file__) for m in (V,B,E,E.W,A,A.R,H,H.T.P,D,D.X.M,U.R)]
    files += [Path(__file__),V.PLAN,V.ROOT/'summary.json',B.PLAN,B.AUDIT,
              B.ROOT/'repairs.json',D.PLAN,D.ROOT/'summary.json',U.E.F.CPP]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        roles=ROLES,
        method='Contrast TT883 ordinary coached saves with all unassisted '
        'ordinary successes on TT872. At each optical tick through +10 '
        'retrieve the nearest successful repair in TT822 projected coordinates. '
        'Add half its teacher minus pupil feedback drive scaled by positive '
        'part of one minus distance to repair over distance to nearest win. '
        'Freeze last estimate through +19. Compare using onset only, and '
        'rotating motion labels. Nominal training grader on changed union '
        'of ordinary TT865 shots before 30. Historical unaltered camera, '
        'propagate joint changes. Exclude slow and left activations by actual '
        'route for diagnosis. No deployment or fresh claims.',
        gate='At least 3 true faults activated by rolling to continue. '
        'Among changed union reproduce >=90% of outcomes nominally, '
        'require rolling saves >=3 true faults with <=1 lost win and '
        'no lost opening, strictly more legal than onset and rotated. '
        'If retrieval fails, stop before grade and report exposure.'))


def ordinary(g):
    for j,pt in enumerate(g['points']):
        for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
            e = c['eligibility']
            if not e or e.get('slow') or (e.get('route') or {}).get('use'):
                continue
            h = w['pre']+w['ticks'][:11]
            if any(v['x'] is None for v in h[14:]):
                continue
            yield j,k,pt['opening_count']+k,c['legal'],h


def keys(h):
    return np.array([E.W.key(v['x']) for v in h[14:25]])


def suffix(m,x,body,d):
    return m.readout(D.J.C.Memory('carry'),x,*body,d[10:])[0]


def train(m):
    a = V.check()
    lessons = {_read(B.path(i))['case']['parent']:i for i in a['hits']}
    wins,errors,delta,ids = [],[],[],[]
    for i,digest in enumerate(_read(B.AUDIT)['result']['files']):
        assert _hash(E.path('carry',i))==digest
        for j,k,pos,paid,h in ordinary(E.load('carry',i)[1]):
            if paid:
                wins.append(keys(h))
            elif i in lessons:
                r = _read(B.path(lessons[i]))
                assert r['case']['before']==pos and r['history'][:15]==h[:15]
                target = H.T.P.encode(r['history'][13:34],r['tape'][:20],m.actor.gain)
                d = H.drive(m,h)
                a,b = h[-2:]
                d[10:] = suffix(m,b['x'],(b['q'],a['q'],b['ref']),d)
                errors.append(keys(h))
                delta.append(target-d)
                ids.append(i)
    return np.stack(wins),np.stack(errors),np.stack(delta),ids


def lookup(wins,errors,q):
    def dist(y):
        return np.linalg.norm(y-q,axis=2)
    e = dist(errors)
    return np.argmin(e,axis=0),.5*np.maximum(0.,1.-e.min(axis=0)/np.maximum(1.e-12,dist(wins).min(axis=0)))


def test():
    s = _read(D.ROOT/'summary.json')
    p = _read(D.PLAN)
    for n in range(4):
        for i in D.INDICES:
            f = D.path(n,i)
            assert _hash(f)==s['files'][f.name]
            g = _read(f)['physical']
            if not g:
                src = Path(p['groups'][n][i])
                assert _hash(src)==p['pins'][str(src)]
                g = _read(src)
            for j,k,pos,y,h in ordinary(g):
                if pos<30:
                    yield dict(n=n,i=i,j=j,k=k,first=pos==0,paid=y,lateral=bool(i%2)),h


def grade(m,h,labels,w,delta):
    d = H.drive(m,h)
    x = h[-1]['x']
    t = np.arange(20)
    u = np.minimum(t,10)
    rolling = delta[labels[u],t]*w[u,None]
    rotated = delta[(labels[u]+1)%len(delta),t]*w[u,None]
    result = []
    for shift in (np.zeros_like(d),w[0]*delta[labels[0]],rolling,rotated):
        body = H.prepare(h,d+shift)
        result.append(H.grades(body,[suffix(m,x,body,d)+shift[10:]])[0].tolist())
    return result


def run():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    t = process_time()
    H.motor = m = D.X.M.Motor()
    wins,errors,delta,ids = train(m)
    jobs = []
    total = faults = 0
    for r,h in test():
        total += 1
        faults += int(not r['paid'])
        idx,w = lookup(wins,errors,keys(h))
        if w.any():
            jobs.append((dict(r,labels=idx.tolist(),w=w.tolist()),h,idx,w))
    exposed = sum(not r['paid'] for r,*_ in jobs)
    print(ids,len(wins),len(jobs),total,exposed,faults,flush=True)
    rows = [r for r,*_ in jobs]
    stats = None
    ok = False
    if exposed>=3:
        U.E.F.compiled()
        U.init()
        for r,h,idx,w in jobs:
            r['grades'] = grade(m,h,idx,w,delta)
        s = stats = A.R.stats(rows)
        s['rescued'] = sum(not r['paid'] and not r['grades'][0][1] and bool(r['grades'][2][1]) for r in rows)
        ok = (s['agree']>=.9*s['n'] and s['rescued']>=3 and s['lost'][2]<=1 and
              not s['opening'][2] and s['legal'][2]>max(s['legal'][1],s['legal'][3]))
    print(stats,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,lessons=ids,wins=len(wins),
        exposed=exposed,faults=faults,n=total,stats=stats,cpu=process_time()-t,advance=ok))


if __name__=='__main__':
    globals()[sys.argv[1]]()
