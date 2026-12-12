"""Recover each +8 optical query from the complete public prefix and skill memory."""
from pathlib import Path

import numpy as np

from . import tt1211_pitch_mentor as M
from .tt4_transfer_trial import _hash, _read, _write

R = M.R
PLAN = M.ROOT/'sequence.json'


def design():
    assert not PLAN.exists()
    files = [M.PLAN,Path(M.__file__),Path(__file__),Path(R.T.Y.__file__),Path(R.T.G.__file__)]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='One isolated call of the movement encoder at +8 failed to '
        'reproduce the archived rate. Reconstruct the full direct movement '
        'through +8 from its public prefix and the archived memory, retaining '
        'all TT1211 eligibility conditions and thresholds. Require every '
        'active training command to match.'))


def run():
    for f in (PLAN,M.PLAN):
        assert all(_hash(Path(k))==v for k,v in _read(f)['pins'].items())
    held = set(r['launch'] for r in _read(R.PLAN)['rows'])
    m = R.T.motor('prior')
    early = m.early
    lessons = []
    for f in _read(M.PLAN)['paths']:
        game = _read(Path(f))
        mem = R.T.G.Memory('carry',game['start'])
        m.early = None if 'tt919_' in f else early
        for pt in game['points']:
            assert pt['card']['id'] not in held
            for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                e = c['eligibility'] or {}
                h = w['ticks']
                if (c['legal'] and k and len(h)>8 and h[0]['x'][4]<=-4.25 and
                    not e.get('slow') and not e.get('early') and h[8]['x'] is not None):
                    m.pre = w['pre']
                    move = R.T.Y.Select(m,mem)
                    prev = np.array(w['pre'][-1]['q'])
                    for j,v in enumerate(h[:9]):
                        x,q,ref = v['x'],np.array(v['q']),np.array(v['ref'])
                        u = move.step(j,x,q,prev,ref,m.limits)
                        assert u.tolist()==pt['actions'][w['t']+j],(f,k,j)
                        if j<8:
                            prev = q
                    pred = M.anticipate(m,x,q,prev,ref,M.raw(move,8))
                    if pred is not None:
                        z = pred[0]
                        out = next(v for v in pt['events'] if w['t']<v['step']<=c['t']+1 and
                                   v['kind']=='separation' and v.get('collider')=='learner_racket')
                        lessons.append(dict(launch=pt['card']['id'],k=k,tilt=float(z[7]),pred=float(z[19]),
                                            observed=out['velocity'][1]))
                mem.update(c['eligibility'],c['legal'])
    powered = [r for r in lessons if r['observed']>=2.8]
    assert len(lessons)>=30 and len(powered)>=20
    readout = dict(tilt=float(np.median([r['tilt'] for r in powered])),
                   speed=float(np.quantile([r['pred'] for r in powered],.25)))
    _write(M.POLICY,readout)
    s = dict(protocol=_hash(PLAN),readout=_hash(M.POLICY),n=len(lessons),powered=len(powered),
             launches=len(set(r['launch'] for r in lessons)),lessons=lessons)
    _write(M.ROOT/'summary.json',s)
    print('teacher',len(lessons),len(powered),readout,flush=True)


if __name__=='__main__':
    if not PLAN.exists():
        design()
    run()
