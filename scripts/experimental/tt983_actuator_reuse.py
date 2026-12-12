"""Identify a changed actuator interface with one short encoder-only calibration."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt937_public_player as K
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt983_actuator_reuse')
PLAN = ROOT/'protocol.json'
S,O = K.S,K.O
AMP = .18
DIRECTION = np.array([1.,1.,1.,-1.,1.])
TICKS = 18


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(K.PLAN)
    files = [Path(__file__),K.PLAN,K.ROOT/'summary.json',K.H.ROOT/'audit-carry.json']
    cases = []
    for i,h in enumerate(_read(K.H.ROOT/'audit-carry.json')['result']['files'][:13]):
        f = K.H.ROOT/f'carry-{i:02}.json.gz'
        assert _hash(f)==h
        files.append(f)
        g = _read(f)
        j = next(j for j,q in enumerate(g['points']) if q['windows'])
        assert g['points'][j]['windows'][0]['t']>TICKS
        cases.append([str(f),j])
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    gains = np.random.default_rng(983121226).uniform(.75,1.18,(10,5))
    _write(PLAN,dict(cases=cases,pins=p['pins'],gains=gains.tolist(),
        method='Before opponent contact command a small balanced movement '
        'and read only the joint angles over the first 18 control intervals. '
        'Practice on the standard arm with five independently varied pulse '
        'amplitudes on 11 launches. Learn a linear inverse mapping from '
        'the observed position history to relative command amplitudes. '
        'Evaluate on a different launch with the same pulse and independent '
        'unknown multiplicative response on each joint before normal rate '
        'limits. Include a change back to identity. No gain supplied to '
        'learner. The interface is external to the physical simulation. '
        'Compare unit expectation, immediate displacement over target '
        'and transfer. Score calibration error only. '
        'Different interface gains share a starting launch. No streak claim.',
        gate='Proceed to physical games if mean absolute scale error <.03, '
        'less than half each baseline and maximum identity error <.025. '
        'Use the first randomly drawn change without selection.'))
    

def pulse(j):
    return np.r_[DIRECTION*AMP*(int(5<=j<8)-int(8<=j<11)),0.]


def apply(u,gain):
    return np.r_[np.clip(np.asarray(u)[:5]*gain,-.8,.8),u[5]]


def curriculum():
    return np.vstack([np.ones(5),1+.22*np.eye(5),1-.22*np.eye(5)])


class Inverse:
    def __init__(self,history):
        # Symmetric commanded amplitudes teach sensitivity to each joint.
        q = np.asarray(history)[:,:,:5]
        self.base = q[0]
        delta = (q[1:6]-q[6:]).reshape(5,-1)/.44
        self.weight = np.linalg.solve(delta@delta.T+1.e-8*np.eye(5),delta)

    def estimate(self,q):
        d = (np.asarray(q)[:,:5]-self.base).ravel()
        return np.clip(1.+self.weight@d,.5,1.5)


def immediate(q,stride):
    travel = (np.asarray(q)[8,:5]-q[5][:5])/(3*DIRECTION*AMP*stride[:5])
    return np.clip(travel,.5,1.5)


def probe(a,case,issued_scale,hardware):
    f,j = case
    pt = _read(Path(f))['points'][j]
    with S.C.NEAR.local.partner.enabled([]):
        a.launch(pt['shot'],card=pt['card'])
        a.partner.reset(seed=pt['card']['seed'])
        q = [a.joints.tolist()]
        for t in range(TICKS):
            u = apply(pulse(t),issued_scale)
            end,cap,info = O.advance(a,apply(u,hardware))
            assert not end and not cap and not any(e.get('kind')=='contact' for e in info['events'])
            q.append(a.joints.tolist())
    return q


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    S.C.worker([2])
    a,(_,_,stride,_,_) = S.M.WORLD[0]
    start = process_time()
    with patch.object(S.M.C.core,'draw',K.H.E.W.A.DRAW):
        train = [probe(a,c,v,np.ones(5)) for c,v in zip(p['cases'],curriculum())]
        model = Inverse(train)
        rows = []
        for gain in p['gains']+[[1.]*5]:
            q = probe(a,p['cases'][11],np.ones(5),gain)
            est = model.estimate(q)
            rows.append(dict(q=q,gain=gain,transfer=est.tolist(),unit=[1.]*5,
                             immediate=immediate(q,stride).tolist()))
    scores = {k:float(np.mean([np.abs(np.subtract(r[k],r['gain'])) for r in rows[:-1]]))
              for k in ('transfer','unit','immediate')}
    identity = float(np.max(abs(est-1)))
    ok = scores['transfer']<min(.03,.5*scores['unit'],.5*scores['immediate']) and identity<.025
    _write(ROOT/'summary.json.gz',dict(protocol=_hash(PLAN),train=train,rows=rows,mae=scores,
                identity=identity,advance=ok,cpu=process_time()-start))
    print(scores,identity,ok,rows[0]['gain'],rows[0]['transfer'])


if __name__=='__main__':
    globals()[sys.argv[1]]()
