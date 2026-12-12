"""Check the three TT848 components under camera updates and changed encoder feedback."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt1106_causal_preparation as U, tt1280_speed_practice as P
from . import tt848_lateral_consensus as ensemble
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1282_fast_consensus')
PLAN = ROOT/'protocol.json'
MODES = ('prior','old','direct','reflected')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (U,P,ensemble,P.T,ensemble.W)]
    files += [Path(__file__),P.PLAN,P.DATA,P.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Are average drives masking an effective component? Keep motor '
        'through +5. From +6 read the older motor, projection-trained component '
        'or mirror-augmented one through the usual +10 readout. Keep archived '
        'camera cues, refresh joints and references after the command change. '
        'First pass gets new body through tick ten. Second pass refreshes '
        'body-dependent finish. Require all prior awards. Only practice. '
        'Compare aggregate, upper bound and opportunity concentration.',
        gate='If a single branch saves >=3 net with at most one lost win or '
        'the union adds >=8 of the original misses, consider learning selection. '
        'No deployment without full live camera tests.'))


def component(original,mode):
    def read(j,x):
        if j<6 or mode=='prior':
            return original(j,x)
        p = original.__self__
        d,raw = p.old.read(j,x)
        if mode=='old':
            return d,raw
        model = p.models[j][MODES.index(mode)-1]
        w = ensemble.W
        drive = w.T.Q.decode(np.stack([model.predict(w.L.V.W.key(x))]))[0]
        return drive,raw
    return read


def initial(r):
    g = _read(Path(r['f']))
    pt = g['points'][r['j']]
    w = pt['windows'][r['k']]
    mem = P.T.Memory('carry',g['start'])
    for j,p in enumerate(g['points'][:r['j']+1]):
        for c in p['credit'][:r['k'] if j==r['j'] else None]:
            mem.update(c['eligibility'],c['legal'])
    assert P.R.digest_json(mem.state())==w['memory']
    return w,pt['actions'][w['t']:],mem


def raw(m,mem,w,tape,mode,trace=None):
    history = np.zeros((32,17))
    for j,p in enumerate(w['ticks'][:32]):
        history[j,6:11] = p['q'][:5]
        if j:
            history[j-1,11:16] = p['ref'][:5]
    if trace is not None:
        history[6:] = trace[:26]
    with patch.object(m.policy.base,'read',component(m.policy.base.read,mode)),patch.object(U,'Y',P.T):
        d,n = U.raw(m,mem,w,tape,None if mode=='prior' and trace is None else history)
    return np.pad(d[6:],((0,6),(0,0))),n-6


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    t = process_time()
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    sim = P.cache._env(a).engine.predict
    m = P.T.motor('prior')
    records = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for i,(r,c) in enumerate(P.load(m)):
            w,tape,mem = initial(r)
            c.restore(a)
            def score(values):
                d,hand = zip(*values)
                return U.trial(sim,c.args,np.array(d),np.array(hand),np.zeros((len(d),6,5)),r['latch'])
            fixed,trace = score(raw(m,mem,w,tape,mode) for mode in MODES)
            refreshed,actual = score(raw(m,mem,w,tape,mode,h) for mode,h in zip(MODES,trace,strict=True))
            assert fixed[0]==refreshed[0]==r['paid']
            np.testing.assert_allclose(actual[:,:5,6:11],trace[:,:5,6:11],atol=1.e-8,rtol=0.)
            records.append(dict(index=i,launch=r['launch'],panel=r['panel'],x=r['x'],
                fixed=fixed.tolist(),legal=refreshed.tolist()))
    y = np.array([r['legal'] for r in records])
    stats = dict(legal=y.sum(0).tolist(),saved=(~y[:,:1]&y).sum(0).tolist(),
                 lost=(y[:,:1]&~y).sum(0).tolist(),upper=int(y.any(1).sum()))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),records=records,stats=stats,cpu=process_time()-t))
    print(stats,process_time()-t)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
