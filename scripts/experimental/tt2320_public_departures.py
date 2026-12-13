"""Measure what contact feedback survives the live player's optical filters."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2315_error_source as E, tt768_slow_games as Live
from .tt4_transfer_trial import _read,_write,_hash

S,U = E.F.S,E.F.U
ROOT = Path('artifacts/tt2320_public_departures')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'observations.json'


def records():
    for group,folder in [('practice',S.P.B.ROOT),('rapid',S.X.ROOT)]+[
            ('drill',U.D.C.ROOT/str(j)) for j in range(4)]:
        m = _read(folder/'summary.json')
        assert not m['errors'] and m['fixture']==_hash(folder/'physical.npz')
        for r in m['rows']:
            p = S.D.read(Path(r['f']))['points'][r['point']]
            w = p['windows'][r['leg']]
            if group=='drill':
                if not U.D.C.alert(w):
                    continue
            elif S.W.V.flight(w['ticks'][0]['x'])[1]>S.P.LIMIT:
                continue
            yield group,folder,r,p,w


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(Live.__file__),Path(S.W.V.__file__),Path(U.D.C.__file__),
             E.PLAN,E.ROOT/'summary.json',Path(S.P.T.C.F.B.__file__)]
    for group,folder,r,p,w in records():
        files += [Path(r['f']),folder/'summary.json']
    _write(PLAN,dict(pins=S.W.T.G.B.A.pins(files),method='TT2315 motivates ordering '
        'failed contacts. Check all archived live shots corresponding to the 14 '
        'practice, 20 rapid low and 43 drill approaches. Measure availability of '
        'the recorded public outgoing track, and rank using the first outgoing '
        'packet by predicted landing error and speed. Missing tracks tie behind '
        'observed departures. Use actual pre-existing camera and encoder windows. '
        'Reissue original controls to compute TT1550 teaching labels separately. '
        'No event, truth, contact bit or terminal cause in the public proxy. '
        'Signal coverage already sampled before design. Diagnostic only.',
        gate='Consider direct optical grading if tracks cover half the failed '
        'contacts and pairwise agreement including missing ties reaches 70 percent '
        'among failed contacts separately for rapid and drill.'))


def optical(outgoing):
    if not outgoing:
        return None
    _,x = outgoing[0]
    px,py,pz,vx,vy,vz = x
    assert vy>.85
    t = (vz+np.sqrt(max(.01,vz*vz+19.62*(pz-.78))))/9.81
    dt = t/(1.+.09*t*vy)
    return float(np.hypot(px+dt*vx,py+dt*vy-.73)+.12*abs(vy-4.))


def run(slot):
    design()
    a,m,sim = S.L.setup(int(slot))
    cuts = {r['prefix']:(c,latch) for r,c,latch,*_ in S.cases(m)}
    cuts.update({r['prefix']:(c,latch) for r,p,w,c,latch in U.sources(m)})
    assert len(cuts)==77
    rows = []
    with S.L.P.T.course(a),S.L.P.S.C.NEAR.local.partner.enabled([]):
        for group,folder,r,p,w in records():
            c,latch = cuts.pop(r['prefix'])
            u = S.D.tape(p,w['t'])[None]
            s,trace = S.C.R.trial(a,sim,c,latch,u)
            assert r['paid']==s['legal'][0] and r['touched']==bool(s['approach'][0,18])
            ticks = w['ticks'][:32]
            q = np.array([t['q'][:5] for t in ticks])
            observed = trace[0,:len(q),6:11]
            valid = np.isfinite(observed).all(1)
            diff = np.max(np.abs(observed[valid]-q[valid]),initial=0.)
            rows.append(dict(group=group,prefix=r['prefix'],touched=r['touched'],paid=r['paid'],
                packets=len(w.get('outgoing',[])),estimate=optical(w.get('outgoing',[])),
                teacher=float(S.P.T.C.F.B.cost(s)[0]),count=int(valid.sum()),max_diff=float(diff)))
    assert not cuts
    _write(DATA,rows)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s)


def agreement(rows):
    if len(rows)<2:
        return None
    teacher = np.array([r['teacher'] for r in rows])
    est = np.array([1.e5 if r['estimate'] is None else r['estimate'] for r in rows])
    i,j = np.triu_indices(len(rows),1)
    sign = np.sign((teacher[i]-teacher[j])*(est[i]-est[j]))
    return dict(pairs=len(i),tied=int(sum(sign==0)),agreement=float(.5+.5*np.mean(sign)))


def report():
    rows = _read(DATA)
    assert len({r['prefix'] for r in rows})==77
    for row,(_,_,r,p,w) in zip(rows,records(),strict=True):
        assert r['prefix']==row['prefix'] and row['estimate']==optical(w.get('outgoing',[]))
    stats = {}
    for name,n in [('practice',14),('rapid',20),('drill',43)]:
        batch = [r for r in rows if r['group']==name]
        assert len(batch)==n
        g = {}
        for k,fn in [('paid',lambda r:r['paid']),('miss',lambda r:not r['touched']),
                     ('fault',lambda r:not r['paid'] and r['touched'])]:
            part = [r for r in batch if fn(r)]
            visible = [r for r in part if r['packets']]
            g[k] = dict(n=len(part),visible=len(visible),all_pairs=agreement(part),
                        visible_pairs=agreement(visible))
        stats[name] = g
    passed = all(2*q['visible']>=q['n'] and q['all_pairs']['agreement']>=.70
                 for q in (stats[k]['fault'] for k in ('rapid','drill')))
    return dict(plan=_hash(PLAN),data=_hash(DATA),stats=stats,passed=passed,
                joint_packets=sum(r['count'] for r in rows),max_diff=max(r['max_diff'] for r in rows))


if __name__=='__main__':
    run(sys.argv[1])
