"""Probe earlier motor coverage on the TT2260 online path without changing play."""
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2261_low_audit as J, tt2041_expand_practice as E
from .tt4_transfer_trial import _read,_write,_hash

F,Z,D,P = J.F,J.Z,E.D,E.P
L = F.Q.L
ROOT = Path('artifacts/tt2264_response_bank')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'physical.npz'
RESULT = ROOT/'outcomes.npz'
SHIFT = [-1.,-.5,0.,.5,1.]


def design():
    ROOT.mkdir()
    src = Z.ROOT/'online'
    files = [Path(m.__file__) for m in (J,Z,F,D,D.B,E,E.H,E.H.T,E.H.B.K,L,P,P.E,P.cache)]
    files.extend([Path(__file__),J.ROOT/'summary.json',src/'protocol.json',src/'fixed.json',F.BANK,E.PLAN])
    groups = []
    for i,h in enumerate(_read(src/'fixed.json')['files']):
        f = src/f'fixed-{i:02}.json.gz'
        assert _hash(f)==h
        files.append(f)
        for j,pt in enumerate(D.read(f)['points']):
            rows = [dict(r,program=pt['credit'][r['leg']]['eligibility']['program'])
                    for r in D.B.point_rows(pt,i,'tt2260') if r['leg']]
            if rows:
                groups.append(dict(panel='tt2260',f=str(f),j=j,rows=rows))
    _write(PLAN,dict(pins=F.W.T.G.B.A.pins(files),groups=groups,offsets=[0],shift=SHIFT,
        method='Isolate every earned TT2260 delivery at its public onset. Reissue '
        'the recorded joint commands and all TT2041 earlier movements, and the '
        'TT2051 motor with five timing offsets. Historical diagnosis only. '
        'Check all controls for original outcome and departure. Report coverage '
        'on the four failed large drops, other rapid failures and all 25. '
        'Never select an action based on the isolated outcome at deployment.',
        gate='Pursue timing if it covers at least three failed drops. Otherwise '
        'consider reuse if the older bank saves at least three.'))


def study():
    return patch.multiple(D,ROOT=ROOT,PLAN=PLAN,DATA=DATA,OFFSETS=[0],PANELS=dict(D.PANELS,tt2260=Z))


def capture(slot):
    design()
    with study():
        D.run(int(slot))
        assert not _read(ROOT/'summary.json')['errors']


def shifts(t,limits,bank):
    q,eta = F.Q.K.predict(t['x'],bank)
    v = F.W.M.key(t,bank['center'])
    model = {name:bank['motor_'+name] for name in ('base','x','coef')}
    z = L.infer(v,model)[0]
    return np.stack([F.Q.T.motion(t['ref'],limits,q,eta+j,z)[0] for j in SHIFT])


def run(slot):
    a,m,sim = L.setup(int(slot))
    coach = E.bank()
    with np.load(F.BANK) as f:
        bank = dict(f)
    answers = []
    with study(),P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for r,pt,w,c,latch in D.load(m,0):
            t = w['ticks'][0]
            u = np.concatenate([D.tape(pt,w['t'])[None],E.motions(t,m.limits,coach),
                                shifts(t,m.limits,bank)])
            assert u.shape==(67,32,5)
            if r['program']:
                np.testing.assert_allclose(u[64],F.gesture(t,m.limits,bank,1))
            s = D.score(a,sim,c,latch,u)
            assert s['legal'][0]==r['paid']
            if r['program']:
                assert s['legal'][64]==r['paid']
                np.testing.assert_allclose(s['exit'][0,2:5],s['exit'][64,2:5],atol=1.e-7)
            answers.append({k:s[k] for k in ('legal','approach','exit','landing')})
    np.savez_compressed(RESULT,**{k:np.stack([r[k] for r in answers]) for k in answers[0]})
    _write(ROOT/'effects.json',report())


def report():
    meta = _read(ROOT/'summary.json')
    assert not meta['errors'] and _hash(DATA)==meta['fixture'] and _hash(PLAN)==meta['protocol']
    target = _read(J.ROOT/'summary.json')['rows']
    with np.load(RESULT) as d:
        y = d['legal'].astype(bool)
    assert y.shape==(25,67)
    for r,w,h in zip(meta['rows'],target,y,strict=True):
        assert (r['launch'],r['leg'],r['paid'],r['program'])==(w['launch'],w['leg'],w['paid'],w['action'])
        assert h[0]==r['paid']
    drop = np.array([r['drop']>=1 for r in target])
    deep = np.array([r['v']['depth']>=1.10 for r in target])
    def stats(mask):
        r = y[mask]
        return dict(n=len(r),live=int(r[:,0].sum()),learned=int(r[:,64].sum()),
                    older=int(r[:,1:62].any(1).sum()),timing=int(r[:,62:].any(1).sum()),
                    shifted_only=int((~r[:,64]&r[:,62:].any(1)).sum()),
                    covered=int(r[:,1:].any(1).sum()))
    failed = ~y[:,0]
    result = dict(all=stats(np.ones(len(y),bool)),drop=stats(drop),failed=stats(failed),
                  failed_drop=stats(failed&drop),deep=stats(deep),other=stats(failed&~deep&~drop))
    return dict(result,source=_hash(ROOT/'summary.json'),outcomes=_hash(RESULT))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
