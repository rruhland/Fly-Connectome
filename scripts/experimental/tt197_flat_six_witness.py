"""Independently verify the actual low paid mount contact and all physical endings."""

import argparse
from time import process_time
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt197_flat_six_learning as t
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt29_arm_clearance import ArmClearance
from .tt29_endurance import audit
from .tt31_contacts import record
from .tt42_feedback_verification import verify_row

END = t.ROOT / 'termination-and-gate.json'
LOW = t.ROOT / 'native-low-witness.json'


def terminal(row):
    e=row['events']
    n=[i for i,x in enumerate(e) if x['kind']=='point']
    if len(n)!=1:raise ValueError('Expected exactly one native referee point end')
    i,=n;actual=e[i];tail=e[i+1:]
    if any(x['kind']!='separation' or x['time']!=actual['time'] for x in tail):
        raise ValueError('A later event changed after the point ended')
    return dict(id=row['placements']['card']['id'],reason=actual['reason'],t=actual['time'],
                simultaneous_separations=[x.get('collider') for x in tail],last_raw_event=e[-1]['kind'])


def outcomes():
    d,r,a = (_read(k) for k in (t.OUT,t.REPORT,t.PROOF))
    if len(d['rows'])!=t.BLOCK or r['data_sha256']!=_hash(t.OUT) or r['witness_sha256']!=_hash(t.PROOF):
        raise ValueError('Different initial physical tranche or audited result')
    docs=[_read(t.SOURCE12),d]
    verified={k:[terminal(g) for g in doc['rows']] for k,doc in zip(('centered','mounted'),docs,strict=True)}
    _write(END,dict(tape=_hash(t.OUT),comparison=_hash(t.REPORT),cad=_hash(t.PROOF),completed=len(d['rows']),
        no_extension=not r['eligible_before_cad'] or any(x['clearance']['penetration_samples'] for x in a['verified'].values()),
        checked_reasons=dict(ordinary=r['passes_ordinary'],low=r['low_earned_signal'],long=r['long_earned_signal']),
        complete_physical_points=verified,
        note='A resolved referee point can have a same-timestamp trailing solver separation. The old complete_natural and stats.natural keys use last-kind only. Here the terminal event is verified with the same allowance as the physical referee audit. No trajectory or gate value is changed.'))


def low():
    t.nice_required()
    p=t.preflight();d,r=(_read(k) for k in (t.OUT,t.REPORT))
    if len(d['rows'])!=12 or r['data_sha256']!=_hash(t.OUT):raise ValueError('Need the same finished mounted tape')
    list_low=r['mounted']['low_paid_and_answered']
    if len(list_low)!=1:raise ValueError('A fixed audit of the only low paid and answered offer')
    q,=list_low
    ix=next(i for i,c in enumerate(d['cards']) if c['id']==q['id']);row=d['rows'][ix];card=d['cards'][ix]
    offer=next(o for o in row['placements']['delivered'] if o['leg']==q['leg']); tm=offer['near_contact']['time']
    st=process_time(); measurement=[]
    with t.station(p,'mounted',cameras=False):
        env=t.MP.arena();cad=t.MP.arena(detail='cad')
        try:
            env.launch(row['shot'],card=card);env.partner.reset(seed=card['seed'])
            env.sample_clearance(False)
            env._cad_reader=ArmClearance(cad.model,tolerance=0.),mujoco.MjData(cad.model)
            event=env._racket_contact
            def note(side,location,incoming):
                if side==1 and abs(env.data.time-tm)<1e-12:
                    g=env._racket_ids[1];center=env.data.geom_xpos[g].copy();R=env.data.geom_xmat[g].reshape(3,3)
                    measured=(np.asarray(location)-center)@R
                    measurement.append(dict(radial_m=float(np.linalg.norm(measured[:2])),joint_local_patch_m=measured.tolist(),
                                             blade_center=center.tolist(),contact_time=float(env.data.time)))
                return event(side,location,incoming)
            with patch.object(env,'_racket_contact',note):hits=record(env,row,opening_side=1)
            placed=env.point_placements()
            if digest_json(placed)!=digest_json(row['placements']):
                raise ValueError(f'Native placements diverged in {[k for k in placed if digest_json(placed[k])!=digest_json(row["placements"].get(k))]}')
            if digest_json(audit(env.events,opening_side=1))!=digest_json(row['score']):
                raise ValueError('Native referee digest diverged')
            verify_row(card,row)
            safe=env.clearance_result()
            if safe['samples']!=round(env.data.time/env.model.opt.timestep) or safe['penetration_samples']:
                raise ValueError('Uncleared complete CAD replay')
        finally: env.close();cad.close()
    a,=measurement
    f=next(x for x in hits if x['time']==a['contact_time'])
    if not f['landed'] or not (d['rows'][ix]['placements']['delivered'][q['leg']+1]['near_bounce']):
        raise ValueError('Native received low was not paid and physically answered')
    _write(LOW,dict(tape=_hash(t.OUT),row_sha256=digest_json(row),mount_x_m=t.DX,card=card,offer=q,actual_contact=a,
        face_alignment=f['face_alignment'],interior=bool(a['radial_m']<=.058 and abs(f['face_alignment'])>=.75),
        paid=True,answered=True,replayed_natural=terminal(row),clearance=safe,full_own=row['score']['learner'],
        full_far=row['score']['opponent'],exact_events=True,exact_placements=True,cpu_s=process_time()-st,
        scope='Existing acted tape only. Later different incoming ball within a mounted point. Not a matched opening rescue and no additional game.'))
    print('mounted low replay',card['id'],q['leg'],a['radial_m'],f['face_alignment'],safe,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('outcomes','low'))
    globals()[cli.parse_args().stage]()
