"""Does one stroke change from earlier lessons help on different launches?"""
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(4000)
import numpy as np
from . import tt1881_inverse_impact as I
from .tt4_transfer_trial import _read,_write,_hash

U,P,R = I.U,I.P,I.R
ROOT = Path('artifacts/tt1882_shared_impact')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'effects.npz'
WARNING = ROOT.parent/'tt1920_short_warning/summary.json'


def targets(rows):
    src = {r['prefix']:r for r in _read(U.A.ROOT/'summary.json')['rows']}
    return np.array([src[r['prefix']]['contact']=='inside' and
                     src[r['prefix']]['terminal']=='own_half' for r in rows])


def lesson(rows,d):
    # Reconstruct earlier teacher solutions without consulting later trials.
    x,v = I.coordinates({k:w[:54] for k,w in d.items()})
    ids = np.flatnonzero(targets(rows[:54]))
    assert len(ids)==14
    return np.mean([I.inverse(x[i],v[i])[I.ROLES.index('joint')] for i in ids],axis=0)


def design():
    ROOT.mkdir()
    rows,d = U.load()
    files = [Path(__file__),Path(I.__file__),Path(U.__file__),U.PLAN,WARNING,
             U.A.ROOT/'summary.json',I.ROOT/'summary.json',I.DATA]
    files += [U.ROOT/f'part-{i}.json' for i in range(U.BATCHES)]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
          edits=lesson(rows,d).tolist(),roles=['prior','mean','negative'],
          method='Average all 14 earlier TT1881 joint solutions without filtering by '
          'success. Test unchanged at +6 on 60 different historical launches/legs, '
          'with its negative. Require >=3 of 11 target rescues and positive net '
          'vs prior and negative to pursue shared stroke. Report intersection '
          'with TT1920 warnings available by +6 as secondary only.'))


def audit(rows,d,z):
    y = d['legal'].astype(bool)
    x,v = I.coordinates(d)
    own = targets(rows)
    pairs = v & v[:,:1]
    dx = x-x[:,:1]
    achieved = pairs & (dx[:,:,1]<=-8.) & (dx[:,:,2]>=1.5)
    t = _read(I.ROOT/'summary.json')
    with np.load(I.DATA) as q:
        joint = q['legal'][:,I.ROLES.index('joint')].astype(bool)
    assert [r['prefix'] for r in t['rows']]==[r['prefix'] for r,b in zip(rows,own) if b]
    best = int(y[:54].sum(0).argmax())
    stats = dict(own=int(own.sum()),wins=int(y[:,0].sum()),
        singles=int(y[own,1:21].any(1).sum()),combined=int(y[own,21:].any(1).sum()),
        either=int(y[own].any(1).sum()),full_target=int(achieved[own].any(1).sum()),
        new_joint=int((joint&~y[own].any(1)).sum()),best=best,
        scores=[y[s][:,[0,best]].sum(0).tolist() for s in (slice(54),slice(54,None))])
    alerts = {r['prefix'] for r in _read(WARNING)['held_rows']
              if r['alerts']['landing_proxy'] and r['issue']<=6}
    alerted = np.array([r['prefix'] in alerts for r in rows[54:]])
    a = z['legal'].astype(bool)
    np.testing.assert_array_equal(a[:,0],y[54:,0])
    w = own[54:]
    def counts(mask):
        return a[mask].sum(0).tolist()
    delta,ok = I.coordinates(z)
    idx = ok[:,0]&ok[:,1]&w
    return dict(bank=stats,scored=counts(slice(None)),retained=counts(a[:,0]),
                target=counts(w),other=counts(~w&~a[:,0]),alerts=counts(alerted),
                warned=int(alerted.sum()),warned_targets=int((alerted&w).sum()),
                paired=int(idx.sum()),changes=np.median(delta[idx,1]-delta[idx,0],axis=0).tolist())


def run(slot):
    cfg = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in cfg['pins'].items())
    rows,d = U.load()
    mean = lesson(rows,d)
    np.testing.assert_allclose(mean,cfg['edits'])
    edits = np.array([np.zeros(10),mean,-mean])
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    inject = P.V.C.B.inject
    R.compiler.cache_clear()
    notes,actual = [],[]
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]),patch.object(
            P.V.C.B,'inject',lambda code:U.instrument(inject(code))):
        for item in U.items(m,[r['prefix'] for r in rows[54:]]):
            r,_,w,_,_ = item
            x = w['ticks'][0]['x']
            assert U.eligible(x)
            z,note = U.measure(a,sim,m,item,np.einsum('ij,jkl->ikl',edits,U.basis(x)))
            notes.append(dict(prefix=r['prefix'],launch=r['launch'],**note))
            actual.append({k:z[k] for k in d})
    results = {k:np.stack([a[k] for a in actual]) for k in actual[0]}
    np.savez_compressed(DATA,**results)
    s = audit(rows,d,results)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),data=_hash(DATA),rows=notes,stats=s))
    print(s)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
