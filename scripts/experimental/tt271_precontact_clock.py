"""Measure only new reactive clock context, not another precontact cue fit or controller."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from pathlib import Path
from time import process_time

import mujoco
import numpy as np

from .tt4_transfer_trial import _hash, _read, _write
from .tt29_partner import _air
from .tt29_rally_physics import BallFlight
from .tt37_opponent import arena

ROOT = Path('artifacts/tt271_precontact_clock')
PANEL = Path('artifacts/tt264_reactive_games')
OLD = Path('artifacts/tt237_early_choice/summary.json')
GATES = (.45,.64,.70,1.00)
REFERENCE_LEAD = .210
PUBLIC_HZ = 30
CONTROL_HZ = 60


def prefix(flight, start, far):
    m, d = flight.model, flight.data
    dt = float(m.opt.timestep)
    n = round((far['time']-start['time'])/dt)
    if not 0 < n <= 850:
        raise ValueError(f'Unexpected far flight length {n}')
    mujoco.mj_resetData(m,d)
    d.qpos[:3] = start['p']
    d.qvel[:3] = start['v']
    d.qvel[3:] = start['w']
    mujoco.mj_forward(m,d)
    xyz = [d.qpos[:3].copy()]
    spin = np.empty(3)
    for _ in range(n-1):
        mujoco.mju_rotVecQuat(spin,d.qvel[3:],d.qpos[3:])
        _air(d.xfrc_applied[1],d.qvel[:3],spin)
        mujoco.mj_step(m,d)
        xyz.append(d.qpos[:3].copy())
    return (np.asarray(xyz),dt,float(np.linalg.norm(d.qvel[:3]-far['incoming'])))


def exact_crossings(xyz, origin, dt):
    t = {}
    y = xyz[:,1]
    for gate in GATES:
        i = np.flatnonzero((y[:-1] < gate) & (gate <= y[1:]))
        if len(i):
            j=int(i[0]); t[gate] = origin+dt*(j+(gate-y[j])/(y[j+1]-y[j]))
    return t


def earliest_clock(t, startup_ticks=0.):
    # A perfect first exposure after the crossing, without tracking or inference
    # delay. This is an optimistic observation schedule, not an obtained RGB cue.
    frame = int(np.ceil(PUBLIC_HZ*t-1e-9))/PUBLIC_HZ
    issued = int(np.floor(CONTROL_HZ*t + startup_ticks + .5))/CONTROL_HZ
    return max(frame, issued)


def trace(doc, flight, startup):
    if doc['cards'] != [r['placements']['card'] for r in doc['rows']]:
        raise ValueError('Expected complete paired native points')
    result=[]
    for card, r in zip(doc['cards'],doc['rows'],strict=True):
        rxs = r['placements']['delivered']
        for i, receipt in enumerate(rxs):
            far=receipt['far_contact']
            request=r['placements']['requested'][receipt['leg']]
            if i:
                prev=rxs[i-1]['near_contact']['time']
                outward = next(e for e in r['events'] if e['kind']=='separation' and e.get('collider')=='learner_racket'
                               and prev<=e['time']<far['time'])
                start=dict(time=outward['time'],p=outward['ball'],v=outward['velocity'],w=outward['spin'])
            else:
                start=dict(time=request['time_s'],p=request['observed_ball'],v=request['observed_incoming'],w=request['observed_spin'])
            p,dt,error=prefix(flight,start,far)
            gates=exact_crossings(p, start['time'],dt) if error<=.035 else {}
            b=receipt['near_bounce']['time']
            next_far = rxs[i+1]['far_contact']['time'] if i+1<len(rxs) else np.inf
            end = min(next_far, receipt['near_contact']['time'] if receipt['near_contact'] else np.inf)
            search = next((s['tick']/CONTROL_HZ for s in r['searches']
                           if far['time']<=s['tick']/CONTROL_HZ<end),None)
            decision = {str(g): dict(native_crossing_s=t,optimistic_issue_s=earliest_clock(t,startup if g==.64 else 0.),
                                   lead_s=far['time']-earliest_clock(t,startup if g==.64 else 0.)) for g,t in gates.items()}
            result.append(dict(release=card['id'],leg=receipt['leg'],velocity_parity_error_mps=error,
                               far_time_s=far['time'],near_bounce_s=b,
                               near_contact_s=receipt['near_contact']['time'] if receipt['near_contact'] else None,
                               first_incumbent_search_s=search,candidate_clock=decision))
    return result


def quant(x):
    return np.quantile(x,[0.,.10,.50,.90,1.]).tolist() if x else None


def metrics(rows):
    return {k:dict(offers=len(r),trusted_approach_prefix=sum(x['velocity_parity_error_mps']<=.035 for x in r),
                outgoing_gates={str(g):dict(covered=sum(str(g) in x['candidate_clock'] for x in r),
                                  optimistic_min210_before_far=sum(x['candidate_clock'].get(str(g),{}).get('lead_s',-1)>=REFERENCE_LEAD for x in r),
                                  lead_quantiles_s=quant([x['candidate_clock'][str(g)]['lead_s'] for x in r if str(g) in x['candidate_clock']])) for g in GATES},
                first_incumbent_search_minus_far_s=quant([x['first_incumbent_search_s']-x['far_time_s'] for x in r if x['first_incumbent_search_s'] is not None]),
                near_bounce_minus_far_s=quant([x['near_bounce_s']-x['far_time_s'] for x in r]),
                near_hit_minus_far_s=quant([x['near_contact_s']-x['far_time_s'] for x in r if x['near_contact_s'] is not None]))
            for k,r in [('all',rows),('first',[r for r in rows if not r['leg']]),('later',[r for r in rows if r['leg']])]}


def run(folder):
    start = process_time()
    historical = _read(OLD)
    paths={s:PANEL/(s+'.json.gz') for s in ('entry','carried')}
    startup=historical['startup_delay_controls']
    out={}
    with closing(arena(width=32,height=24)) as a:
        flight=BallFlight(a)
        for name,p in paths.items():
            rows=trace(_read(p),flight,startup)
            out[name]=dict(rows=rows,metrics=metrics(rows))
    folder.mkdir(parents=True,exist_ok=True)
    _write(folder/'timing.json',dict(schema='tt271-reactive-timing-only-no-cue-fit',sources={str(p):_hash(p) for p in (*paths.values(),OLD)},
        cohorts=out,reference_TT237=dict(held=historical['held_rows'],actual_public_min210_before_far=historical['held_meeting210ms'],
                  lead_quantiles_s=historical['lead_before_far_s']),
        evaluation_scope='The archived ball source state feeds an isolated evaluator ball-only prefix to assess an optimistic exposure clock. No predictor was fit and no native state or reward enters an actor. No claim of camera visibility, correct tracking, feature covariance or public deadline qualification. Approaches whose final precontact velocity fails parity remain in all-offer denominators.',
        wall_or_cpu=dict(process_cpu_s=process_time()-start,new_native_game_controls=0,new_camera_renders=0)))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT)
    run(p.parse_args().output)
