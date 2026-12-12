"""Learn and test paired joint corrections on disjoint historical launches."""
from pathlib import Path
from time import process_time
from itertools import chain
import sys
import numpy as np
from . import tt1771_momentum_practice as Q, tt1706_elbow_replay as Z
from .tt4_transfer_trial import _read,_write,_hash

M,P,T,D = Q.M,Q.P,Q.T,Q.D
ROOT = Path('artifacts/tt1772_momentum_transfer')
PLAN = ROOT/'protocol.json'
ROLES = ['prior','release','fit','constant','reverse','shuffle','inner']


def fit(x,legal,params):
    # A pair is evidence about which direction to move only if the awards differ.
    xp = np.c_[np.ones(len(x)),np.clip(x,-3.,3.)]
    delta = (params[2:34]-params[34:])/2
    d = legal[:,2:34].astype(float)-legal[:,34:]
    mass = np.abs(d).sum(1)
    # Normalize each shot's direction to prevent a single sensitive context
    # dominating. Four tied pseudo-trials moderate thin evidence.
    target = d@delta/(mass+4.)[:,None]
    weight = mass/(mass+4.)
    cov = (xp.T*weight)@xp
    rhs = (xp.T*weight)@target
    w = np.linalg.solve(cov+np.diag([.5]+[3.]*11),rhs)
    w[0] += params[1]
    return w


def train():
    ROOT.mkdir()
    s = _read(Q.PLAN)
    assert all(_hash(Path(k))==h for k,h in s['pins'].items())
    with np.load(Q.DATA) as p:
        x,y,a,prefix = (p[k] for k in ('x','legal','params','prefix'))
    rows = _read(T.T.ROOT/'summary.json')['rows']
    train = [r for r in rows[:s['split']] if r['family']!='other']
    assert [r['prefix'] for r in train]==list(prefix)
    known = [r for r in _read(T.ROOT/'summary.json')['rows'] if r['part']=='earlier']
    np.testing.assert_array_equal(y[:,:2],np.array([r['legal'] for r in known])[:,[0,4]])
    w = fit(x,y,a)
    shuffled = fit(x,np.random.default_rng(17721212).permutation(y),a)
    constant = np.zeros_like(w)
    constant[0] = np.r_[1.,np.clip(x,-3.,3.).mean(0)]@w
    reverse = -w
    reverse[0,0] += 2.
    np.savez_compressed(M.BANK,weights=w,constant=constant,reverse=reverse,shuffle=shuffled)
    early = set(r['launch'] for r in train)
    most = _read(Z.ROOT/'summary.json')['rows']
    assert early.isdisjoint(r['launch'] for r in most)
    digest = set(r['release'] for r in train)
    for r in most:
        pt = D.read(Path(r['f']))['points'][r['point']]
        assert T.T.E.A.R.finger(pt['shot']) not in digest
    files = [Path(__file__),Path(Z.__file__),Q.PLAN,Q.DATA,M.BANK,Z.ROOT/'summary.json',Z.PLAN,Z.DATA]
    files += [Path(k) for k in s['pins']]
    _write(PLAN,dict(pins={str(f):_hash(f) for f in files},roles=ROLES,split=s['split'],
        method='Continuous residual at +6. Learn from the direction of changed awards '
        'under 32 antithetic pairs of perturbations per earlier fast wing. Regress '
        'normalized winning displacement in six dimensions against public flight, '
        'encoder and reference features with ridge. Test frozen predictions on 80 '
        'historical later approaches plus 31 TT1703. Compare unconditional mean, '
        'reversed learned difference around TT1702, and shuffled award vectors. '
        'Secondary inner test uses the fit only below .30 projected lateral width '
        'after finding less control of departure on wider training approaches. '
        'The original TT994 future tape is fixed. No claim about live outcomes.',
        gate='Require two net added awards vs release with at most one displaced '
        'win and more awards than constant, reverse and shuffled.'))
    print('weights',w.round(3),flush=True)


def stats(rows):
    y = np.array([r['legal'] for r in rows])
    return dict(n=len(y),legal=y.sum(0).tolist(),saved=(y&~y[:,1:2]).sum(0).tolist(),
                lost=(~y&y[:,1:2]).sum(0).tolist())


def adjustments(models,ticks):
    release = T.pulses(ticks[0]['x'])[4]
    z = [m.edit(ticks) for m in models]
    return np.stack([np.zeros_like(release),release,*z,
                     z[0] if M.cue(ticks)[0][2]<0 else np.zeros_like(release)])


def grade():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    start = process_time()
    with np.load(M.BANK) as bank:
        models = [M.Policy(bank[k]) for k in ('weights','constant','reverse','shuffle')]
    P.S.C.worker([1])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    canon = _read(T.T.ROOT/'summary.json')['rows']+_read(Z.ROOT/'summary.json')['rows']
    source = _read(T.ROOT/'summary.json')['rows']+_read(Z.ROOT/'options.json')['rows']
    answers = {r['prefix']:r['legal'][4] for r in source}
    rows = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for i,(r,pt,w,c,latch) in enumerate(chain(T.T.items(m),Z.load(m,6))):
            if i<p['split']:
                continue
            assert canon[i]['prefix']==r['prefix']
            ticks = w['ticks'][:7]
            tr = M.cue(ticks)
            assert (tr is None)==(T.D.B.family(ticks[0]['x'])=='other')
            if tr is None:
                continue
            tape = D.tape(pt,w['t']+6)
            dz = adjustments(models,ticks)
            z = D.score(a,sim,c,latch,np.clip(tape+dz,-.8,.8))
            assert r['paid']==z['legal'][0] and z['legal'][1]==answers[r['prefix']]
            rows.append(dict(panel=canon[i]['panel'],launch=r['launch'],prefix=r['prefix'],
                inner=bool(tr[0][2]<0),legal=z['legal'].tolist(),exit=z['exit'][:,2:5].tolist(),
                adjustment=dz[2].tolist()))
    assert len(rows)==39
    total = stats(rows)
    by_panel = {k:stats([r for r in rows if r['panel']==k]) for k in sorted({r['panel'] for r in rows})}
    v = total['legal']
    passed = v[2]>=v[1]+2 and total['lost'][2]<=1 and v[2]>max(v[3:6])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),total=total,by_panel=by_panel,passed=passed,
                                    rows=rows,cpu=process_time()-start))
    print(total,by_panel,passed)


if __name__=='__main__':
    globals()[sys.argv[1]]()
