"""Signed, feedback-aware practice on distinct fast approaches from both sides."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt1430_mixed_cuts as D, tt1282_fast_consensus as X, tt1303_left_windows as L
from .tt4_transfer_trial import _hash,_read,_write

P = D.P
ROOT = Path('artifacts/tt1450_wing_lessons')
PLAN = ROOT/'protocol.json'
PATTERNS = ((0,),(2,),(0,1))


def actions(side):
    # After clipping nominal, adding ±1.6 issues the corresponding rail.
    signs = [1,1,1,1,1] if side=='left' else [-1,1,1,1,-1]
    bank = np.zeros((31,6,5))
    for b,steps in enumerate(PATTERNS):
        for axis,s in enumerate(signs):
            for k in (0,1):
                bank[1+10*b+2*axis+k,list(steps),axis] = (2*k-1)*1.6*s
    return bank


def records(m):
    for src in (P,L):
        for r,c in src.load(m):
            if D.B.family(r['onset'])=='other':
                continue
            pt = D.read(Path(r['f']))['points'][r['j']]
            row = list(D.B.point_rows(pt,r['i'],str(r['panel'])))[r['k']]
            assert row['paid']==r['paid'] and row['onset']==r['onset']
            yield dict(r,prefix=row['prefix'],family=row['family'],group='earlier'),c
    for r,pt,w,c,latch in D.load(m,6):
        if r['family']=='other':
            continue
        args = (m.actor.gain,*c.args[1:])
        yield dict(r,j=r['point'],k=r['leg'],latch=latch,group='mixed'),P.cache._Cut(c.state,c.received,args)


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (X,X.U,P,L,D,D.B,P.T)]
    files += [Path(__file__),P.V.C.L.F.CPP,ROOT.parent/'tt1438_effort_probe/summary.json']
    for src in (P,L,D):
        files += [src.PLAN,src.DATA,src.ROOT/'summary.json']
        files.extend(Path(r['f']) for r in _read(src.ROOT/'summary.json')['rows'])
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='All TT1280, TT1303 and TT1430 fast wing arrivals. Collapse '
        'matching incoming event prefixes. Single joint rate extremes at '
        'control six, control eight, or both six and seven. Both directions. '
        'Reflect pan and roll signs on the right. TT1106 replays current '
        'motor feedback and recomputes the ordinary body-dependent finish '
        'after the signed edit. Maintain original optical input. All baseline '
        'awards and velocities checked. Diagnostic practice only. No '
        'conditional choice at runtime from simulated trials. Count distinct '
        'additional legal outcomes and number of one-edit rescues recurring '
        'across different launches. Keep split by launch for any later fit.',
        gate='Seek solutions on half of wing faults with at least one '
        'intervention saving three distinct launches. Otherwise stop fitting '
        'selection on these patterns.',patterns=PATTERNS))


def trial(m,sim,r,c):
    w,tape,mem = X.initial(r)
    bank = actions(r['family'])
    base = X.raw(m,mem,w,tape,'prior')
    def score(drives):
        data = []
        measure = X.U.P.T.measure
        def logged(*args):
            z = measure(*args)
            data.append(z)
            return z
        d,n = zip(*drives,strict=True)
        with patch.object(X.U.P.T,'measure',logged):
            y,t = X.U.trial(sim,c.args,np.array(d),np.array(n),bank,r['latch'])
        return y,t,data[0]
    y,t,_ = score([base]*len(bank))
    choices = [X.raw(m,mem,w,tape,'prior',v) for v in t]
    u,new,z = score(choices)
    assert u[0]==y[0]==r['paid']
    np.testing.assert_allclose(t[:,:5,6:11],new[:,:5,6:11],atol=1.e-8,rtol=0.)
    pt = D.read(Path(r['f']))['points'][r['j']]
    h = pt['placements']['delivered'][r['k']]['near_contact']
    if h:
        exit_v = next(e['velocity'] for e in pt['events'] if e['step']>=h['step']
                      and e.get('collider')=='learner_racket')
        np.testing.assert_allclose(z['exit'][0,2:5],exit_v,rtol=0.,atol=1.e-7)
    np.testing.assert_allclose(z['rates'][:,:6,:5][bank!=0],.5*bank[bank!=0],atol=1.e-8,rtol=0.)
    return dict(legal=u.tolist(),before=y.tolist(),hit=(z['approach'][:,18]>0).tolist(),
                exit=z['exit'][:,2:5].tolist(),packet=w['ticks'][6],prev=w['ticks'][5]['q'],
                earlier=w['ticks'][0],at8=w['ticks'][8])


def stats(rows):
    y = np.array([r['legal'] for r in rows])
    misses = y[~y[:,0]]
    ids = [len({r['launch'] for r in rows if not r['paid'] and r['legal'][k]}) for k in range(y.shape[1])]
    return dict(n=len(y),prior=int(y[:,0].sum()),possible=int(misses.any(1).sum()),
                covered=[int(x.any(1).sum()) for x in np.split(misses[:,1:],3,1)],
                changed=int((y!=np.array([r['before'] for r in rows])).sum()),
                saved=misses.sum(0).tolist(),lost=(~y[y[:,0]]).sum(0).tolist(),ids=ids)


def run(slot):
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    sim = P.cache._env(a).engine.predict
    m = P.T.motor('prior')
    start = process_time()
    rows = {}
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for r,c in records(m):
            name = r['prefix']
            if name in rows:
                prev = rows[name]
                assert r['paid']==prev['paid'] and r['launch']==prev['launch']
                prev['sources'].append([r['group'],r['panel']])
                continue
            f = ROOT/f'case-{len(rows):02}.json.gz'
            if not f.exists():
                c.restore(a)
                z = trial(m,sim,r,c)
                _write(f,dict(protocol=_hash(PLAN),prefix=name,**z))
            out = _read(f)
            assert out['protocol']==_hash(PLAN) and out['prefix']==name
            rows[name]=dict(**{k:r[k] for k in ('family','launch','f','j','k','paid','panel','prefix')},
                            sources=[[r['group'],r['panel']]],digest=_hash(f),legal=out['legal'],before=out['before'])
            print(len(rows),r['launch'],r['paid'],sum(out['legal']),round(process_time()-start,1),flush=True)
    values = list(rows.values())
    s = {g:stats([r for r in values if g=='all' or any(v[0]==g for v in r['sources'])])
         for g in ('earlier','mixed','all')}
    z = s['all']
    ok = 2*z['possible']>=z['n']-z['prior'] and max(z['ids'])>=3
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=s,rows=values,passed=ok,cpu=process_time()-start))
    print(s,ok)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
