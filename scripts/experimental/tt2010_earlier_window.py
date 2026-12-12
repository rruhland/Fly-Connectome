"""Expose earlier incoming camera windows and compare identically timed goals."""
from pathlib import Path
import sys
from time import process_time
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1982_arc_library as R
from .tt4_transfer_trial import _read,_write,_hash
W,P,D,H = R.W,R.P,R.D,R.H
ROOT = Path('artifacts/tt2010_earlier_window')
PLAN = ROOT/'protocol.json'
PARTS = 4


def eligible(x):
    return (x is not None and -.50<x[1]<=-.10 and x[4]<-1.
            and (-1.53-x[1])/x[4]<=.37)


def offset(w):
    return next((j-len(w['pre']) for j,t in enumerate(w['pre']) if eligible(t['x'])),0)


def design():
    ROOT.mkdir()
    files = [Path(m.__file__) for m in (R,W.T,W,D,P,P.cache,P.E,P.V,*D.PANELS.values())]
    files += [Path(__file__),R.PLAN,H.L.BANK,P.V.C.L.F.CPP]
    groups = []
    for f in [g.PLAN for g in W.GROUPS]+[H.ROOT/'prior/protocol.json']:
        files.append(f)
        for g in _read(f)['groups']:
            files.append(Path(g['f']))
            groups.append(g)
    assert sum(len(g['rows']) for g in groups)==220
    _write(PLAN,dict(pins=W.T.G.B.A.pins(files),groups=groups,
        method='All 220 TT1982 approaches. Use first public incoming packet between '
        'depth .10 and .50 with straight-flight estimate to depth 1.53 <=.37 s. '
        'For the 13 previously learned joint schedules generated then, compare '
        'immediate control to skipping earlier goals and starting at normal onset '
        'using the same packet. Also compare ordinary onset vision and schedule. '
        'Original action must reproduce touch, legal outcome and separation speed '
        'within 1e-7. Flag horizon mismatches. Leave absent and mismatched cases '
        'with ordinary control in aggregate. Keep development and later 87 apart. '
        'Investigate the five TT1981 gaps as a subgroup. No live or retry claim.',
        gate='Seek three additional later failed arrivals covered by early over delayed '
        'and two over onset. Include prior wins and displacement in policy assessment.'))


def run(slot):
    slot = int(slot)
    plan = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in plan['pins'].items())
    P.S.C.worker([slot])
    a = P.S.M.WORLD[0][0]
    a.max_steps = 1000000
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    with np.load(H.L.BANK) as b:
        z,coef = b['z'],b['coef']
    rows,obs,old = R.previous()
    records,results = [],[]
    i = -1
    start = process_time()
    for j,g in enumerate(plan['groups']):
        if j%PARTS!=slot:
            i += len(g['rows'])
            continue
        pt = D.read(Path(g['f']))['points'][g['j']]
        first = 0
        with P.T.course(a),D.PANELS[g['panel']].enabled(a),P.S.C.NEAR.local.partner.enabled([]):
            for r in g['rows']:
                i += 1
                w = pt['windows'][r['leg']]
                assert rows[i]['prefix']==r['prefix']
                off = offset(w)
                if not off:
                    records.append(dict(i=i,offset=0))
                    continue
                t = w['pre'][off]
                now = w['ticks'][0]
                end = w['t']+off
                assert end>first
                P.cache._replay(a,pt,first,end,P.R.O.advance)
                early = P.cache._Cut.capture(a,D.args(w,m,off))
                P.cache._replay(a,pt,end,w['t'],P.R.O.advance)
                first = w['t']
                onset = P.cache._Cut.capture(a,D.args(w,m,0))
                meta = dict(i=i,offset=off,key=W.key([t],None,0).tolist(),
                            x=t['x'],prefix=r['prefix'],latch=P.V.table_contact(pt['events'],end))
                u = W.T.motion(t['x'],t['ref'],m.limits,coef,z,0)
                e = D.score(a,sim,early,meta['latch'],np.concatenate([D.tape(pt,end)[None],u]))
                expected = next((v['velocity'] for v in pt['events'] if v['step']>w['t']
                    and v.get('collider')=='learner_racket'),None)
                err = float(np.max(abs(e['exit'][0,2:5]-expected))) if expected is not None else 0.
                match = (e['legal'][0]==old[i,0] and bool(e['approach'][0,18])==r['touched'] and err<=1.e-7)
                delayed = W.T.motion(t['x'],now['ref'],m.limits,coef,z,-off)
                late = W.T.motion(now['x'],now['ref'],m.limits,coef,z,0)
                d = D.score(a,sim,onset,P.V.table_contact(pt['events'],first),
                            np.concatenate([D.tape(pt,first)[None],delayed,late]))
                np.testing.assert_array_equal(old[i],d['legal'][[0,*range(14,27)]])
                records.append(dict(meta,match=bool(match),err=err,index=len(results)))
                results.append(dict(state=early.state,received=early.received,
                    **{k:np.stack([e[k],d[k][:14]]) for k in ('legal','exit','landing','approach')}))
                onset.restore(a)
        print(slot,j,len(results),round(process_time()-start,1),flush=True)
    f = ROOT/f'part-{slot}.npz'
    np.savez_compressed(f,**{k:np.stack([v[k] for v in results]) for k in results[0]})
    _write(f.with_suffix('.json'),dict(plan=_hash(PLAN),data=_hash(f),rows=records,cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
