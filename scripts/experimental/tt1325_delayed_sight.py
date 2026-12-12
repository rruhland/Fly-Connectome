"""Diagnostic only. Can earlier access to a later sighting improve preparation?"""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import tt1282_fast_consensus as X
from .tt4_transfer_trial import _hash, _read, _write

P,U = X.P,X.U
ROOT = Path('artifacts/tt1325_delayed_sight')
PLAN = ROOT/'protocol.json'
MODES = ('original','revised','advance')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (X,U,P,P.T,P.V)]
    files += [Path(__file__),P.DATA,P.PLAN,P.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        modes=MODES,method='Diagnostic teacher. On 44 historical fast arrivals, '
        'take the recorded +10 optical cue and ask the existing motor for the '
        'drive it would retrospectively have used at ticks 6 to 9. Compare '
        'with the actual player and with starting the +10 drive at +6, '
        'tapering the advance by one control per step. Retain encoder '
        'feedback, original wing routing and ordinary body-sensitive +10 '
        'readout with updated encoders. Preserve unchanged cases. No access '
        'to future data by any real player. Score the teacher alone.',
        gate='Only learn a causal predictor if revised or advance saves '
        'at least three net historical faults and loses at most two.'))


def substitute(read,mode,future):
    def delayed(j,x):
        d,info = read(j,x)
        if mode!='original' and 6<=j<10 and future is not None and future[4]<-.85:
            d = d.copy()
            d[j] = read(10,future)[0][10 if mode=='advance' else j]
        return d,info
    return delayed


def compare(sim,m,r,c):
    w,tape,mem = X.initial(r)
    future = w['ticks'][10]['x']
    def generate(mode,h):
        with patch.object(m.policy,'read',substitute(m.policy.read,mode,future)):
            return X.raw(m,mem,w,tape,'prior',h)
    def measure(values):
        d,n = zip(*values)
        return U.trial(sim,c.args,np.array(d),np.array(n),np.zeros((len(n),6,5)),r['latch'])
    base,h = measure([generate('original',None)])
    fixed,trace = measure(generate(mode,h[0]) for mode in MODES)
    y,actual = measure(generate(mode,u) for mode,u in zip(MODES,trace,strict=True))
    assert base[0]==fixed[0]==y[0]==r['paid']
    np.testing.assert_allclose(actual[:,:5,6:11],trace[:,:5,6:11],rtol=0.,atol=1.e-8)
    return dict(launch=r['launch'],panel=r['panel'],fixed=fixed.tolist(),legal=y.tolist(),
                changed=np.any(np.abs(actual[:,:4,:5]-actual[0,:4,:5])>1.e-9,axis=(1,2)).tolist())


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    start = process_time()
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    sim = P.cache._env(a).engine.predict
    m = P.T.motor('prior')
    rows = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for r,c in P.load(m):
            c.restore(a)
            rows.append(compare(sim,m,r,c))
    y = np.array([r['legal'] for r in rows])
    lost = (y[:,:1]&~y).sum(0)
    net = y.sum(0)-y[:,0].sum()
    stats = dict(legal=y.sum(0).tolist(),saved=(~y[:,:1]&y).sum(0).tolist(),
        lost=lost.tolist(),net=net.tolist(),advance=bool(np.any((lost<=2)&(net>=3))))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=stats,cpu=process_time()-start))
    print(stats)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
