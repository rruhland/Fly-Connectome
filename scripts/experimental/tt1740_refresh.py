"""Closed-loop isolated trials from a public control-six cut with a revised finish."""
from functools import lru_cache
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt1706_elbow_replay as Z, tt1282_fast_consensus as X
from .tt4_transfer_trial import _read,_write,_hash

U,D,P,T = X.U,Z.D,Z.P,Z.T
ROOT = Path('artifacts/tt1740_refresh')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir()
    files = [Path(m.__file__) for m in (Z,T,X,U,U.V,U.J,U.C,U.C.L.F,D,P,P.E,P.T,P.T.Y)]
    files += [Path(__file__),U.C.L.F.CPP,Z.PLAN,Z.DATA,Z.ROOT/'options.json',
              Z.ROOT/'summary.json',Z.A.ROOT/'summary.json',Z.L.PLAN]
    for role in ('prior','fixed'):
        files += [Z.L.ROOT/f'{role}-{i:02}.json.gz' for i in range(12)]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='On all eight first matched TT1703 elbow changes reconstruct public '
        'incumbent drives from prior. Teacher starts from TT1706 +6 cuts. Compare '
        'fixed commands, refreshing native joint servo, and also recomputing the '
        'public finish with revised encoder and reference history. All retain original '
        'camera packets. Check both the ordinary and intervention, native exit '
        'velocity and encoder trace through last complete pre-impact sample. '
        'Report differences in optical inputs through +10. Historical validation only.',
        gate='All 16 awards, precontact joints and exit velocities within 1e-7, '
        'including the changed 7346 result, before scaling.'))


@lru_cache(maxsize=2)
def compiler(touch):
    # TT1106 with edits over the entire action window. Parameters occupy 256
    # doubles after the drives in the 720-double buffer, far beyond the horizon.
    f = U.C.L.F
    marker = 'reference[j] = std::clamp(reference[j] + params[15+j]'
    assert f.FEEDBACK.count(marker)==1 and U.C.N==32
    adjust = ('u = (t < params[255] ? std::clamp(u,-.8,.8) : 0.) + params[95+t*5+j];\n'
              '                        ')
    with patch.object(f,'FEEDBACK',f.FEEDBACK.replace(marker,adjust+marker)):
        return U.V.compiled.__wrapped__(True) if touch else U.J.compiled.__wrapped__()


def trial(a,sim,m,cut,latch,raw,changes):
    cut.restore(a)
    d,n = zip(*raw,strict=True)
    trace = np.full((len(d),120,17),np.nan)
    call = sim.trajectories
    def wrapper(buf,*args,**kwargs):
        params = buf.reshape(len(d),-1)[:,192:]
        assert not params[:,95:].any()
        params[:,95:255] = changes.reshape(len(d),160)
        params[:,255] = n
        return call(buf,*args,traces=trace,**kwargs)
    op = compiler(bool(latch))
    with patch.object(U.C,'compiled',lambda:op),patch.object(sim,'trajectories',wrapper):
        z = P.E.measure(sim,(m.actor.gain,*cut.args[1:]),np.array(d))
    return z,trace[:,:32]


def setup(m,r,pt,w):
    game = D.read(Path(r['f']))
    j = r['j'] if 'j' in r else r['point']
    k = r['k'] if 'k' in r else r['leg']
    mem = P.T.Memory('carry',game['start'])
    for i,p in enumerate(game['points'][:j+1]):
        for c in p['credit'][:k if i==j else None]:
            mem.update(c['eligibility'],c['legal'])
    assert w['memory']==game['points'][j]['windows'][k]['memory']
    tape = pt['actions'][w['t']:]
    return mem,tape,X.raw(m,mem,w,tape,'prior')


def measure(a,sim,m,item,changes):
    r,pt,w,c,latch = item
    mem,tape,base = setup(m,r,pt,w)
    first,trace = trial(a,sim,m,c,latch,[base]*len(changes),changes)
    # Through control 9, motor drive selection on these fast wings uses optics.
    # At 10 a readout can depend on changed joint history. Reuse identical prefixes.
    lookup = {}
    raw = []
    for h in trace:
        key = h[:5,6:16].tobytes()
        if key not in lookup:
            lookup[key] = X.raw(m,mem,w,tape,'prior',h)
        raw.append(lookup[key])
    z,actual = trial(a,sim,m,c,latch,raw,changes)
    np.testing.assert_allclose(actual[:,:5,6:11],trace[:,:5,6:11],atol=1.e-8,rtol=0.)
    assert z['legal'][0]==r['paid']
    return z,actual,first


def check(pt,k,z,trace,b):
    w = pt['windows'][k]
    contact = pt['placements']['delivered'][k]['near_contact']
    j = contact['step']-w['t']-1
    v = next(e['velocity'] for e in pt['events'] if e['step']>w['t'] and e.get('collider')=='learner_racket')
    q = np.array([r['q'][:5] for r in w['ticks'][6:j+1]])
    return dict(paid=bool(z['legal'][b]),expected=pt['credit'][k]['legal'],
        exit=float(np.max(abs(z['exit'][b,2:5]-v))),
        joints=float(np.max(abs(trace[b,:len(q),6:11]-q))))


def passed(r):
    return all(t['paid']==t['expected'] and max(t['exit'],t['joints'])<1.e-7 for t in r['checks'])


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    start = process_time()
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    targets = {(t['launch'],t['leg']):t for t in _read(Z.ROOT/'options.json')['matched']}
    rows = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for item in Z.load(m,6):
            r,pt,w,c,latch = item
            key = (r['launch'],r['leg'])
            if key not in targets:
                continue
            k = key[1]
            fixed = D.read(Z.L.ROOT/f"fixed-{r['slot']:02}.json.gz")['points'][r['point']]
            live = fixed['windows'][k]
            changes = T.pulses(w['ticks'][0]['x'])[[0,4]]
            z,h,first = measure(a,sim,m,item,changes)
            rows.append(dict(**targets[key],prefix=r['prefix'],servo=bool(first['legal'][1]),
                optics=sum(a['x']!=b['x'] for a,b in zip(w['ticks'][:11],live['ticks'][:11],strict=True)),
                checks=[check(t,k,z,h,i) for i,t in enumerate((pt,fixed))]))
            print(rows[-1],flush=True)
    assert len(rows)==len(targets)==8
    _write(ROOT/'summary.json',dict(rows=rows,protocol=_hash(PLAN),cpu=process_time()-start,
                                     passed=all(map(passed,rows))))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
