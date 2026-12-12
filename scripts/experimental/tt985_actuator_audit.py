"""Reissue effective near commands on a separate court, checking every clearance sample."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys
import numpy as np
from . import tt984_actuator_play as T,tt462_streak_witness as W
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

S,K = T.S,T.K
ROOT = Path('artifacts/tt985_actuator_audit')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(T.PLAN)
    files = [Path(__file__),T.PLAN,Path(T.__file__).with_name('tt984_pulse.py'),
             Path(W.__file__),T.ROOT/'summary.json']
    for role in T.ROLES:
        row = _read(T.ROOT/'summary.json')['result'][role]
        for i,h in zip(p['indices'],row['files'],strict=True):
            f = T.path(role,i)
            assert _hash(f)==h
            files.append(f)
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=p['pins'],roles=T.ROLES,indices=p['indices'],gain=p['gain'],
        method='Reissue every TT984 command through the external actuator '
        'map on an independent court without the learner. Verify exact '
        'event digests, calibration positions, native legal counts and '
        'all solver clearance samples plus terminal position. Compare '
        'physical opening receipts across roles. Capped training only.'))


def check(a,cad,pt,gain):
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    W.guarded(a,cad)
    cmds = np.array(pt['issued'])
    assert np.max(abs(cmds))<=.8 and np.max(abs(cmds[:,5]))<1.e-12
    applied = np.clip(cmds*np.r_[gain,1.],-.8,.8)
    assert applied.tolist()==pt['applied']
    for t,u in enumerate(applied):
        if t<len(pt['history']):
            assert a.joints.tolist()==pt['history'][t]
        _,_,end,cap,info = a.exchange(u,W.motor.MP.FAR_COMMAND)
        assert not cap and (not end or t+1==len(cmds))
    W.verify_clearance(a)
    r = a.clearance_result()
    terminal = W.mujoco.MjData(cad.model)
    terminal.qpos[:] = a.data.qpos
    d = min((v[2] for v in cad.distances(terminal,horizon=.025)),default=.025)
    dist = min(d,r['nearest']['signed_m'])
    assert not r['penetration_samples'] and dist>0
    a._cad_reader = None
    assert digest_json(a.events)==pt['events'] and end==pt['ended']
    order = [e['side'] for e in a.events if e['kind']=='legal_return']
    assert all(side==(-1)**i for i,side in enumerate(order))
    assert max(0,order.count(1)-1)==pt['legal']
    assert (end and order[-1:]==[-1])==pt['fault']
    if end:
        assert W.native_stats(a.events)['near']==pt['legal']
    delivery = a.point_placements()['delivered']
    opening = None
    if delivery:
        opening = digest_json([delivery[0][name] for name in ('far_contact','near_bounce')])
    return dict(legal=pt['legal'],events=pt['events'],opening=opening,clearance=r,
                final=float(d),min_m=float(dist),samples=r['samples']+1,
                limited=int(np.sum(abs(applied[:,:5])>=.8)))


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    os.sched_setaffinity(0,{slot})
    role = T.ROLES[slot]
    ready = _read(S.C.NEAR.source.PLAN)['ready']
    with (S.C.speed.fast_court(),W.court(ready) as (a,cad),patch.object(S.M.C.core,'draw',K.H.E.W.A.DRAW)):
        a.max_steps = 1000000
        for i in p['indices']:
            f = ROOT/f'{role}-{i:02}.json'
            if f.exists():
                continue
            start = process_time()
            rows = []
            for pt in _read(T.path(role,i))['points']:
                with S.C.NEAR.local.partner.enabled([]):
                    rows.append(check(a,cad,pt,p['gain'] if i<24 else np.ones(5)))
            _write(f,dict(protocol=_hash(PLAN),rows=rows,cpu=process_time()-start))
            print(role,i,len(rows),flush=True)


def report():
    p = _read(PLAN)
    rows,files,cpu,matches = [],{},0.,[]
    for i in p['indices']:
        openings = []
        for role in T.ROLES:
            f = ROOT/f'{role}-{i:02}.json'
            z = _read(f)
            assert z['protocol']==_hash(PLAN)
            files[f.name] = _hash(f)
            cpu += z['cpu']
            rows.extend(z['rows'])
            openings.append(z['rows'][0]['opening'])
        matches.append(bool(len(set(openings))==1 and openings[0]))
    s = dict(points=len(rows),samples=sum(r['samples'] for r in rows),
        nearest=min(r['min_m'] for r in rows),matches=matches,cpu=cpu)
    print(s)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,**s))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
