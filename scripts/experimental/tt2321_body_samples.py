"""Reissue practice to collect control-rate joint readings for a feedback model."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2320_public_departures as V
from .tt4_transfer_trial import _read,_write,_hash

S,U,F = V.S,V.U,V.E.F
ROOT = Path('artifacts/tt2321_body_samples')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    paths = [Path(__file__),Path(V.__file__),V.DATA,V.PLAN,V.ROOT/'summary.json',
             Path(S.C.R.__file__),Path(S.W.V.R.__file__),S.W.V.R.MODEL]
    assert not _read(V.ROOT/'summary.json')['passed']
    _write(PLAN,dict(pins={**_read(V.PLAN)['pins'],**_read(F.ROOT/'summary.json')['pins'],
                          **S.W.T.G.B.A.pins(paths)},
        method='Recover TT2310 practice on the 14 earlier low shots in all three '
        'roles and TT2314 graded attempts on 20 rapid and 43 drill approaches. '
        'Save only the 60 Hz joint positions and targets from native traces. '
        'Keep onset optical data, no-load posture estimate and ETA from the '
        'public policy. Use true award, hit and grade as training or audit '
        'labels only. No simulator ball or impact timing at inference. '
        'Validate the executed practice choices and identical teacher costs. '
        'Hold all 63 later approaches out of motor feedback training.'))


def train_actions(items):
    jobs = {}
    for role in S.ROLES:
        bank = F.Q.J.check(role)
        np.testing.assert_array_equal([r[0]['prefix'] for r in items],bank['prefix'])
        for i in range(S.N):
            curves = iter(bank['curves'][i])
            def observe(delta):
                jobs.setdefault(i,[]).append((bank['z'][i]+delta,next(curves)))
                return jobs[i][-1][1]
            S.teach(i,observe)
    return jobs


def gather(slot):
    slot = int(slot)
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    a,m,sim = S.L.setup(slot)
    items = S.cases(m)
    drills = U.sources(m)
    jobs = train_actions(items)
    public = list(V.records())
    assert len(public)==77
    optics = U.D.Z.E.bank()[2]
    parts = []
    for j in range(3):
        with np.load(F.ROOT/f'part-{j}.npz') as f:
            parts.append(dict(f))
    rows = []
    with S.L.P.T.course(a),S.L.P.S.C.NEAR.local.partner.enabled([]):
        for k in range(slot,77,3):
            name,_,meta,pt,w = public[k]
            t = w['ticks'][0]
            q,eta = S.P.K.predict(t['x'],optics)
            if k<34:
                r,c,latch = items[k][:3]
            else:
                r,_,_,c,latch = drills[k-34]
            assert r['prefix']==meta['prefix']
            if k<S.N:
                z = np.vstack([v[0] for v in jobs[k]])
                target = np.hstack([v[1] for v in jobs[k]]).T
            else:
                j,i = divmod(k-S.N,3)
                assert parts[i]['prefix'][j]==r['prefix']
                z = parts[i]['moves'][j,0]
                target = parts[i]['raw'][j,0,:,:2]
            u = S.P.T.motion(t['ref'],m.limits,q,eta,z)
            unique,back = np.unique(u,axis=0,return_inverse=True)
            s,tr = S.C.R.trial(a,sim,c,latch,unique)
            paid = s['legal'][back]
            cost = S.P.T.C.F.B.cost(s)[back]
            np.testing.assert_array_equal(paid,target[:,0])
            np.testing.assert_allclose(cost,target[:,1],atol=1.e-9)
            enc = tr[back,:,6:11]
            ref = np.clip(t['ref'][:5]+np.cumsum(u*m.limits[0,:5],axis=1),*m.limits[1:,:5])
            np.testing.assert_allclose(enc[:,0]-t['q'][:5],0.,atol=1.e-10)
            measured = tr[back,:,11:16]
            ok = np.isfinite(measured)
            np.testing.assert_allclose(ref[ok],measured[ok],atol=1.e-9)
            n = len(z)
            rows.append(dict(k=np.full(n,k),eta=np.full(n,eta),q=enc,ref=ref,
                x=np.tile(t['x'],(n,1)),onset=np.tile(t['q'][:5],(n,1)),
                paid=paid,cost=cost,hit=s['approach'][back,18]>0))
            print(k,n,flush=True)
    f = ROOT/f'part-{slot}.npz'
    np.savez_compressed(f,**{k:np.concatenate([r[k] for r in rows]) for k in rows[0]})
    _write(f.with_suffix('.json'),dict(data=_hash(f),plan=_hash(PLAN)))


def load():
    parts = []
    for j in range(3):
        f = ROOT/f'part-{j}.npz'
        assert _read(f.with_suffix('.json'))==dict(data=_hash(f),plan=_hash(PLAN))
        with np.load(f) as g:
            parts.append(dict(g))
    order = np.argsort(np.concatenate([d['k'] for d in parts]),kind='stable')
    d = {k:np.concatenate([a[k] for a in parts])[order] for k in parts[0]}
    np.testing.assert_array_equal(np.bincount(d['k']),[288]*14+[24]*63)
    assert not (d['paid']&~d['hit']).any()
    return d


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
