"""Construct a one-command direct correction only after measured authority qualifies."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt544_flight_restoration as e
from .tt4_transfer_trial import _read,_write,_hash

ROOT=e.ROOT
WEIGHTS=ROOT/'readout.json'
RESULT=ROOT/'inverse-pilot.json'
RAIL=.40


def solve():
    if WEIGHTS.exists():return _read(WEIGHTS)
    a=e.report()
    if not a['advance']:raise ValueError('Physical released-out authority did not qualify')
    Z=[];Y=[];P=[];used=[]
    for row in [r for r in a['rows'] if r is not None]:
        c=row['case']
        if c['role']!='train' or not e.good_loc(row):continue
        d=_read(ROOT/f"case-{c['index']:02d}.json.gz")
        n,v=d['nominal'],d['options']['zero']
        if not n['outcome']['legal'] or n['observed']['v'] is None or v['output'] is None:continue
        error=np.asarray(v['frame'])@n['observed']['v']-np.asarray(v['output'])
        design=np.kron(np.asarray(row['J']),np.asarray(v['phi']).reshape(1,-1))
        Z.append(design);Y.extend(error.tolist())
        P.append(n['phi']);used.append(c['id'])
    if len(Z)<4:raise ValueError('Actual paired legal targets did not provide fit support')
    F=np.concatenate(Z)
    P=np.asarray(P)
    regular=.16*np.eye(F.shape[1])+.4*np.kron(np.eye(2),P.T@P)
    W=np.linalg.solve(F.T@F+regular,F.T@Y).reshape(2,e.D)
    b=dict(protocol=_hash(e.PLAN),gate=_hash(ROOT/'authority.json'),source_releases=used,
        weights=W.tolist(),rail=RAIL,
        schema='TT544-shared-current-encoder-and-stereo-law-no-live-output-target')
    _write(WEIGHTS,b);return b


def direct(theta,x,q,ref,prev):
    """No departure, pose target, training case, native motion or future input."""
    return np.clip(np.asarray(theta)@e.state_feature(x,q,ref,prev),-RAIL,RAIL)


def compare(c,W):
    source=_read(Path(c['path']))['points'][c['point']]
    with patch.object(e.M.C.core,'draw',e.C.plan.DRAW),e.C.NEAR.local.partner.enabled([]):
        before=e.cue(c,source,e.Run(source))
        if before is None:return dict(case=c,status='no_public_prep')
        early=None if c['role']=='natural' else np.array([.7,.7])*e.BODY*c['body_sign']
        reached=e.interval(c,before,early)
        if reached is None:return dict(case=c,status='no_public_action')
        snapshot=reached.snapshot()
        zero=e.settle(c,source,reached,np.zeros(2),'unperturbed' if c['role']=='natural' else 'zero')
        now=e.load(snapshot)
        slot=direct(W,now.x,now.q,now.ref,now.prev)
        chosen=e.settle(c,source,now,slot,'learned')
        if all(zero['at'][k]==chosen['at'][k] for k in ('t','x','q','ref','age')) is False:
            raise ValueError('Local held controls were not from the same public motor state')
        prior=None
        if c['role']=='authority':
            obs=_read(ROOT/f"case-{c['index']:02d}.json.gz")
            if obs['status']=='resolved':
                v=obs['options']['zero']
                if any(zero[k]!=v[k] for k in ('events','placements','incoming','rows')):
                    raise ValueError('New worker could not reproduce the actually held reference')
                prior=obs['nominal']['observed']['v']
        def error(d):
            if prior is None or d['output'] is None:return None
            return float(np.linalg.norm(np.asarray(d['frame'])@prior-d['output']))
        return dict(case=c,status='resolved',requested_action=slot.tolist(),
                    retained_nominal_observed_velocity=prior,zero_error=error(zero),learned_error=error(chosen),
                    exact_body_incoming=zero['incoming']==chosen['incoming'],baseline=zero,learned=chosen)


def support():
    p=e.check();T=[]
    for c in p['cases']:
        if c['role']=='train':continue
        f=ROOT/f"inverse-{c['index']:02d}.json.gz"
        if not f.exists():continue
        z=_read(f)
        if z['status']=='resolved':
            b,k=[z[key] for key in ('baseline','learned')]
            z=dict(case=c,status=z['status'],zero_error=z['zero_error'],learned_error=z['learned_error'],
                   paid=[bool(r['outcome'] and r['outcome']['legal']) for r in (b,k)],
                   next=[bool(r['next'] and r['next']['legal']) for r in (b,k)],
                   act=k['material_rate'])
        T.append(z)
    paired=[z for z in T if z['status']=='resolved']
    restores=sum(z['case']['role']=='authority' and z['zero_error'] is not None and z['learned_error'] is not None
                 and z['zero_error']-z['learned_error']>.12 and z['paid'][1] and z['next'][1] for z in paired)
    repairs=sum(z['case']['role']=='natural' and z['paid']==[False,True] and z['next'][1] for z in paired)
    lost=sum(z['paid']==[True,False] or z['next']==[True,False] for z in paired)
    o=dict(rows=T,restores=restores,natural_repairs_with_next=repairs,paid_or_next_losses=lost,
           full_game_proposal=len(T)==8 and restores>=2 and repairs>=1 and not lost)
    _write(RESULT,o)
    print('TT544 inverse physical',o,flush=True)


def native(core):
    p=e.check();W=solve()['weights'];e.C.worker([core])
    for c in p['cases']:
        if c['role']=='train':continue
        f=ROOT/f"inverse-{c['index']:02d}.json.gz"
        if not f.exists():
            _write(f,e.C.servo.util.normalize(compare(c,W)))
    support()


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=('fit','native','report'))
    a.add_argument('--core',type=int,default=2)
    v=a.parse_args()
    if v.stage=='fit':print(solve())
    elif v.stage=='native':native(v.core)
    else:support()
