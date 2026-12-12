"""Learn a complementary library of whole strokes over multiple arrivals."""
from pathlib import Path
import sys
from time import process_time
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from scipy.stats import qmc
from . import tt1980_fresh_paths as H, tt1910_low_arc as A
from .tt4_transfer_trial import _hash,_read,_write

W,P,D = H.W,H.P,H.D
ROOT = Path('artifacts/tt1982_arc_library')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir()
    files = [Path(m.__file__) for m in (A,A.L.V,H,H.L.S,W,D,W.T,H.C)]
    files += [Path(__file__),H.L.BANK,W.PLAN,W.V.R.MODEL]
    files += [W.ROOT/f'part-{i}.{k}' for k in ('npz','json') for i in range(3)]
    files += [H.ROOT/'prior'/k for k in ('physical.npz','summary.json','effects.npz','options.json')]
    _write(PLAN,dict(pins=W.T.G.B.A.pins(files),
        method='Practice 64 new TT1910 geometric swings over all 133 earlier TT1950 arrivals. '
        'Greedily choose six maximizing newly covered arrivals unsolved by the 13 lessons '
        'and ordinary play. Break ties by number of previously failed shots solved, then total legal. '
        'Compare with first six draws on 55 later TT1950 and 32 TT1952 prior archived arrivals. '
        'Same TT1951 selector and controls, 87 held shots with carried feedback. '
        'No TT1912 hand-picked movement. Previously studied panels. No live claims.',
        gate='Require at least three extra held faults covered beyond the old 13 and two '
        'beyond first six draws. Require at least two more net online wins vs old 13, '
        'no online decline vs frozen, at most one loss vs ordinary and beat shuffled and cold.'))


def programs():
    return qmc.Sobol(8,scramble=True,seed=19821212).random_base2(6)*2-1


def previous():
    rows,x = W.load()
    later = _read(H.ROOT/'prior/options.json')['rows']
    with np.load(H.ROOT/'prior/effects.npz') as d:
        y = np.vstack([x['legal'][:,0],d['legal']]).astype(bool)
    return rows+later,np.vstack([x['onset'],[r['key'] for r in later]]),y


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(k))==h for k,h in _read(PLAN)['pins'].items())
    P.S.C.worker([slot])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    coef = W.V.R.Arm().coef
    rows,x,y = previous()
    train = rows[:W.N]+_read(W.L.ROOT/'summary.json')['sources']
    out = []
    start = process_time()
    z = programs()
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        i = -1
        for group in (*W.GROUPS,H):
            cases = list(H.load(m,'prior',0) if group is H else group.load(m,0))
            for r,pt,w,c,latch in cases:
                i += 1
                if i%3!=slot:
                    continue
                if i>=W.N:
                    release = W.L.H.A.A.finger(pt['shot'])
                    assert all(v['launch']!=r['launch'] and v['release']!=release for v in train)
                assert rows[i]['prefix']==r['prefix']
                t = w['ticks'][0]
                np.testing.assert_array_equal(W.key([t],None,0),x[i])
                u = A.arc(t['x'],t['ref'],m.limits,coef,z)
                s = D.score(a,sim,c,latch,np.concatenate([D.tape(pt,w['t'])[None],u]))
                assert s['legal'][0]==r['paid']==y[i,0]
                out.append({k:s[k][1:] for k in ('legal','exit','approach','landing')})
                if len(out)%10==0:
                    print(slot,i,len(out),round(process_time()-start,1),flush=True)
    assert i+1==len(y)
    f = ROOT/f'part-{slot}.npz'
    np.savez_compressed(f,**{k:np.stack([r[k] for r in out]) for k in out[0]})
    _write(ROOT/f'part-{slot}.json',dict(data=_hash(f),plan=_hash(PLAN),cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
