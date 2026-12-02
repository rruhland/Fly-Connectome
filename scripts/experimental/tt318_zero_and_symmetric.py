"""Commission zero parity and audit the one observed both-sign rescue, not a new pool."""
from contextlib import closing
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt318_paired_reward_search as t
from .tt19_view_full_game import digest_json
from .tt258_matched_receives import arrival
from .tt29_arm_clearance import ArmClearance
from .tt29_rally_physics import mujoco
from .tt4_transfer_trial import _hash, _read, _write

PATH=t.ROOT/'zero-and-symmetric-plan.json'
RESULT=t.ROOT/'zero-and-symmetric-results.json'
ID=11429


def seal():
    p=t.checked(); signs=_read(t.ROOT/'initial-signs.json.gz'); pilot=_read(t.PILOT)
    matched=next(r for r in pilot['paired'] if r['id']==ID)
    if pilot['advance'] or not (matched['minus']['reward']==matched['plus']['reward']==1):
        raise ValueError('Use only this post-selected diagnostic from the closed learning gate')
    x=dict(schema='tt318-common-override-zero-diagnostic-v1',id=ID,pilot=_hash(t.PILOT),
           signed=_hash(t.ROOT/'initial-signs.json.gz'),parent=_hash(t.PLAN),code=_hash(Path(__file__)),
           anchor=next(v for v in p['initial_cases'] if v['card']['id']==ID),
           scope='Single exact post-selected point. Same lookup, cue, optical/rendering, mixer and clip pipeline as '
                 'the prepared plus/minus branches. At zero, return the original absolute reference rather than '
                 'reconstructing it from normalized controls, which avoids numerical round-off. Confirm entire '
                 'tape is identical to separately archived ordinary frozen stock. Both issued sign branches '
                 'are verified by independent action-only native replay. No alternate amplitude or optimization, '
                 'no fresh assessment and no relaxing the fixed learning gate.')
    if PATH.exists() and _read(PATH)!=x:raise ValueError('Diagnostic assignment changed')
    if not PATH.exists():_write(PATH,x)
    return x


def replay(a,cad,r,sign):
    c=r['placements']['card'];a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed'])
    a.sample_clearance(True);a._cad_reader=(ArmClearance(cad.model,tolerance=0.),mujoco.MjData(cad.model))
    for u in r['actions']:a.exchange(u,np.zeros(5))
    if digest_json(a.events)!=digest_json(r['events']) or digest_json(a.point_placements())!=digest_json(r['placements']):
        raise ValueError('Independent signed CAD action tape diverges')
    got=a.clearance_result()
    if got['penetration_samples']:raise ValueError('Same-ball contrast has CAD penetration')
    return dict(sign=sign,exact_events=digest_json(a.events),clearance=got,controls=len(r['actions']))


def run():
    p=seal();start=process_time()
    with patch.object(t,'schedule',lambda p1,kind,role:[dict(node=p['anchor'],sign=0,coordinate=1,theta=[0.,0.])]):
        z=t.active('initial','zero')
    z=z['rows'][0]; zs=z['tt318']; old=_read(t.earlier.ROOT/'frozen.json.gz')
    old=next(u for u in old['rows'] if u['shot']['id']==ID)
    if not (zs['start'] and zs['probe_actions'] and not zs['changed_actual_commands'] and z['actions']==old['actions'] and
            digest_json(z['placements'])==digest_json(old['placements']) and digest_json(z['events'])==digest_json(old['events'])):
        raise ValueError('Zero-strength driver did not issue exact stock commands, events and placements')
    doc=_read(t.ROOT/'initial-signs.json.gz'); modes=sorted((r for r in doc['rows'] if r['shot']['id']==ID),
                                                             key=lambda r:r['tt318']['setting']['sign'])
    target=zs['exact_input']; warm=zs['start']['t'];modes=[z,*modes]; scopes=[0,-1,1]
    starts=[r['tt318']['start'] for r in modes]
    if not all(v==starts[0] for v in starts):raise ValueError('Cue, q or lag not identical at all three strengths')
    for r in modes:
        if arrival(r['events'],r['placements']['delivered'][0])!=target or r['actions'][:warm]!=z['actions'][:warm]:
            raise ValueError('Not a genuine same underlying incoming and common issued prefix')
    first=[r['tt318']['actual_touch'] for r in modes]; end=min(i['time'] for i in first)
    trace=[{v['t']:v for v in r['tt318']['probe_actions'] if v['t']*t.DT<end} for r in modes[1:]]
    stamps=sorted(set(trace[0])&set(trace[1]));
    center=[];rates=[];acts=[];normals=[]
    for clock in stamps:
        a,b=[v[clock] for v in trace]
        center.append(float(np.linalg.norm(np.asarray(a['p'])-b['p'])));rates.append(float(np.sqrt(np.mean((np.asarray(a['q'])-b['q'])**2))))
        normals.append(float(np.arccos(np.clip(abs(np.asarray(a['n'])@b['n']),0.,1.))))
        acts.append(float(np.linalg.norm(np.asarray(modes[1]['actions'][clock][:5])-modes[2]['actions'][clock][:5])))
    output=[]
    for si,r,h in zip(scopes,modes,first,strict=True):
        q=r['tt318'];d=next((e for e in r['events'] if e['kind']=='separation' and e.get('collider')=='learner_racket' and e['time']>=h['time']),None)
        output.append(dict(sign=si,theta=q['setting']['theta'],real_awards=[r['score']['learner'],r['score']['opponent']],
                           exact_first_arrival=q['exact_input'],contact_ball=h['ball'],contact_paddle=h['racket'],
                           body_incoming=h['incoming'],first_touch_s=h['time'],
                           native_departure=d['velocity'] if d else None,
                           strict_low=q['low_actual_touch'],answer=q['answered'],
                           commands_different_from_same_state_ordinary=len(q['changed_actual_commands'])))
    far=t.OP
    with (patch.object(far,'portfolio',t.bases.teacher.menu),t.bases.optic.stock.centered(doc['ready']),t.fast.enabled(),
          closing(far.arena()) as a,closing(far.arena(detail='cad')) as cad):
        replies=[replay(a,cad,r,si) for r,si in zip(modes,scopes,strict=True)]
    readout=dict(plan=_hash(PATH),zero_action_event_placement_exact=True,same_lawful_public_cue=starts[0],
                zero_tape=_hash(t.ROOT/'initial-zero.json.gz'),own_receipts=output,
                two_nonzero_sign_comparison=dict(shared_precontact_clocks=stamps,distinct_issued_u=max(acts),
                     largest_precontact_encoder_rms_rad=max(rates),largest_precontact_blade_center_distance_m=max(center),
                     largest_precontact_face_difference_rad=max(normals)),independent_native_replays=replies,cpu_s=process_time()-start)
    _write(RESULT,readout)
    print('TT318 zero and symmetric diagnosis',[(o['sign'],o['real_awards'],o['native_departure']) for o in output],
          readout['two_nonzero_sign_comparison'],flush=True)


if __name__=='__main__':
    run()
