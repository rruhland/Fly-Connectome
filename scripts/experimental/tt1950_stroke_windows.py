"""Measure the same learned options at two decision times, different releases."""
from pathlib import Path
from time import process_time
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1947_lesson_reuse as L, tt1607_repeated_cuts as A, tt1654_rapid_options as J
from . import tt1730_approach_history as V, tt1453_motion_prior as M
from .tt4_transfer_trial import _hash,_read,_write

D,P,T = L.H.D,L.P,L.T
ROOT = Path('artifacts/tt1950_stroke_windows')
PLAN = ROOT/'protocol.json'
GROUPS = (D,A,J,L.H.C.Z,L.H.C)
N = 133


def design():
    ROOT.mkdir()
    files = [Path(m.__file__) for m in (L,T,L.H,L.H.A,M,V,V.R,P,P.E,*GROUPS)]
    files += [Path(__file__),L.DATA,L.ROOT/'summary.json',L.PLAN,M.PLAN,V.R.MODEL,P.V.C.L.F.CPP]
    for m in GROUPS:
        files += [m.PLAN,m.DATA,m.ROOT/'summary.json']
        files.extend(Path(r['f']) for r in _read(m.ROOT/'summary.json')['rows'])
    _write(PLAN,dict(pins=T.G.B.A.pins(files),n=N,
        method='All TT1430 TT1607 TT1654 approaches to fit a direct controller. '
        'TT1706 TT1780 cuts of TT1703 and TT1745 for the historical transfer check. '
        'Keep launch and release disjoint and exclude all 13 source launch IDs and '
        'fingerprints. Replay ordinary and the 13 earlier TT1947 lessons at onset '
        'and at +6 using the identical public onset and current reference, with '
        'the first six goals skipped in the delayed version. Reproduce earlier '
        'TT1947 onset awards exactly. No retries by the deployed learner.'))


def key(ticks,arm,offset):
    first = ticks[0]
    if offset==0:
        return M.key(first,_read(M.PLAN)['center'])
    return V.features(ticks,arm)['moving']


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    P.S.C.worker([slot])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    arm = V.R.Arm()
    with np.load(L.DATA) as d:
        z = d['z']
        held = d['y'][:,:14]
    prev = _read(L.ROOT/'summary.json')
    seen = {k:{r[k] for r in prev['sources']} for k in ('launch','release')}
    rows,states,out = [],[],[]
    start = process_time()
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for group in GROUPS:
            early = list(group.load(m,0))
            late = list(group.load(m,6))
            for first,second in zip(early,late,strict=True):
                i = len(rows)
                r,pt,w,_,_ = first
                assert r['prefix']==second[0]['prefix']
                release = L.H.A.A.finger(pt['shot'])
                assert r['launch'] not in seen['launch'] and release not in seen['release']
                rows.append(dict(prefix=r['prefix'],panel=r['panel'],launch=r['launch'],
                                 leg=r['leg'],release=release))
                if i%3!=slot:
                    continue
                ticks = w['ticks'][:7]
                states.append(dict(onset=key(ticks,arm,0),moving=key(ticks,arm,6)))
                pair = []
                for off,(_,_,_,cut,latch) in zip((0,6),(first,second)):
                    strokes = T.motion(ticks[0]['x'],ticks[off]['ref'],m.limits,arm.coef,z,off)
                    u = np.concatenate([D.tape(pt,w['t']+off)[None],strokes])
                    res = D.score(a,sim,cut,latch,u)
                    assert res['legal'][0]==r['paid'] and bool(res['approach'][0,18])==r['touched']
                    if i>=N and off==0:
                        assert prev['rows'][i-N]['prefix']==r['prefix']
                        np.testing.assert_array_equal(held[i-N],res['legal'])
                    pair.append(res)
                out.append({k:np.stack([v[k] for v in pair]) for k in ('legal','approach','exit','landing')})
                if len(out)%10==0:
                    print(slot,len(out),round(process_time()-start,1),flush=True)
    assert len(rows)==188 and len({r['prefix'] for r in rows})==188
    for k in seen:
        assert {r[k] for r in rows[:N]}.isdisjoint(r[k] for r in rows[N:])
    f = ROOT/f'part-{slot}.npz'
    np.savez_compressed(f,**{k:np.stack([v[k] for v in arr]) for arr in (out,states) for k in arr[0]})
    _write(ROOT/f'part-{slot}.json',dict(protocol=_hash(PLAN),data=_hash(f),
                                    rows=rows[slot::3],cpu=process_time()-start))


def load():
    rows,data = [None]*188,{}
    for slot in range(3):
        f = ROOT/f'part-{slot}.npz'
        s = _read(ROOT/f'part-{slot}.json')
        assert s['protocol']==_hash(PLAN) and s['data']==_hash(f)
        rows[slot::3] = s['rows']
        with np.load(f) as d:
            for k,v in d.items():
                if k not in data:
                    data[k] = np.empty((188,*v.shape[1:]),dtype=v.dtype)
                data[k][slot::3] = v
    return rows,data


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
