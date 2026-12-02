"""Census of exact low contacts and anchored native flew-through ingress."""
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np

from . import tt273_cell_opponent as opponent
from .tt258_matched_receives import arrival
from .tt29_partner import _air
from .tt29_rally_physics import mujoco
from .tt31_ready import centered
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

ROOT=Path('artifacts/tt309_native_low_census')
ROLES={
 'tt287_ordinary_cell_learning':('before','after','live'),
 'tt296_online_retention':('held-entry','held-fifo','held-coverage','online-coverage'),
 'tt297_frozen_reproduction':('coverage','fifo'),
 'tt307_carried_transfer':('frozen','live','before','after'),
 'tt306_low_acquisition':('practice',),
}
FRONT,DEEP=-1.40,-1.55
HEIGHT=1.00
POSITION_TOL=5e-5
SPEED_TOL=1e-3
Z_CLEARANCE=.0005


def table_separation(events,offer,stop):
    return next((e for e in events if e['kind']=='separation' and e.get('collider','').startswith('table')
                 and offer['near_bounce']['time']<e['time']<stop),None)


def launch_native(flight, e, stop):
    """Isolated exact native free flight, initialized from the attained table departure."""
    m,d=flight.model,flight.data; dt=m.opt.timestep
    mujoco.mj_resetData(m,d)
    d.qpos[:3]=e['ball']; d.qvel[:3]=e['velocity']; d.qvel[3:]=e['spin']
    mujoco.mj_forward(m,d)
    trajectory=[[e['time'],*d.qpos[:3],*d.qvel[:3]]]
    steps=min(1000,max(0,round((stop-e['time'])/dt)))
    omega=np.empty(3)
    for j in range(steps):
        mujoco.mju_rotVecQuat(omega,d.qvel[3:],d.qpos[3:7])
        _air(d.xfrc_applied[1],d.qvel[:3],omega)
        mujoco.mj_step(m,d)
        if any(c.efc_address>=0 for c in d.contact):
            break
        trajectory.append([e['time']+(j+1)*dt,*d.qpos[:3],*d.qvel[:3]])
    return np.array(trajectory)


def anchored(path, sent, t0):
    obs=sent.get('pre_touch')
    if obs is None:
        return None
    v=np.array(obs,float)
    dp=np.linalg.norm(path[:,1:4]-v[:3],axis=1)
    dv=np.linalg.norm(path[:,4:7]-v[3:],axis=1)
    idx=int(np.argmin(dp))
    matches=dp[idx]<=POSITION_TOL and dv[idx]<=SPEED_TOL
    timings=[]
    for witness in sent.get('all_independent_cells',()):
        q=np.array(witness['state'],float); absolute=q[0]+t0
        if not path[0,0]<=absolute<=path[idx,0]+1e-9:
            continue
        state=np.array([np.interp(absolute,path[:,0],path[:,k]) for k in range(1,7)])
        err=np.linalg.norm(state[:3]-q[1:4]); verr=np.linalg.norm(state[3:]-q[4:7])
        timings.append([float(err),float(verr)])
    if any(a>POSITION_TOL or b>SPEED_TOL for a,b in timings):
        matches=False
    # The precise endpoint is inferred from the matching solver knot. A native
    # recorded pre-touch position is required, not an extrapolated y plane.
    return dict(matched=bool(matches),time_s=float(path[idx,0]),index=idx,
                xyz=v[:3].tolist(),vx_vy_vz=v[3:].tolist(),position_error_m=float(dp[idx]),
                velocity_error_mps=float(dv[idx]),crossing_checks=len(timings),
                worst_crossing_position_error_m=max((t[0] for t in timings),default=None))


def span(path, start_y, end_y):
    """All sampled knots and the fractional entry/exit planes on inward flight."""
    if len(path)<2 or np.any(np.diff(path[:,2])>=0.) or path[0,2]<start_y or path[-1,2]>end_y or end_y>start_y:
        return None
    pick=path[(path[:,2]<start_y)&(path[:,2]>end_y)]
    limits=np.array([[np.interp(y,path[::-1,2],path[::-1,k]) for k in range(path.shape[1])]
                     for y in (start_y,end_y)])
    return np.vstack((limits[0],pick,limits[1]))


def classify(path, anchor, hit):
    if anchor is None or not anchor['matched']:
        return dict(coverage='not_certified_no_matching_actual_end',low='unknown')
    natural=path[:anchor['index']+1]
    full=span(natural,FRONT,DEEP)
    if full is not None:
        where='full_actual_interval'; checked=full
    elif natural[-1,2]<FRONT:
        where='contact_truncated_inside_interval' if hit else 'actual_ended_inside_interval'
        checked=span(natural,FRONT,max(DEEP,natural[-1,2]))
        if checked is None:
            return dict(coverage='not_certified_unbracketed_depth',low='unknown')
    else:
        return dict(coverage='contact_before_interval' if hit else 'ended_before_interval',low='unknown')
    worst=float(max(checked[:,3])); best=float(min(checked[:,3])); safe=worst<HEIGHT-Z_CLEARANCE
    return dict(coverage=where,low='throughout' if safe and full is not None else 'observed_prefix_only' if safe else
               'not_low_somewhere' if worst>=HEIGHT+Z_CLEARANCE else 'boundary_margin',
               max_z_m=worst,min_z_m=best,x_range_m=[float(min(checked[:,1])),float(max(checked[:,1]))],
               depth_y_m=checked[[0,-1],2].tolist(),start_ball_xyz=checked[0,1:4].tolist(),
               end_ball_xyz=checked[-1,1:4].tolist(),times_s=checked[[0,-1],0].tolist())


def process_offer(row, o, sent, filecode, flight):
    events=row['events']; b=o['near_bounce']; h=o['near_contact']; leg=o['leg']
    terminal=next((e for e in reversed(events) if e['kind'] in ('point','timeout','let')),events[-1])
    stop=h['time'] if h else terminal['time']
    source=table_separation(events,o,stop)
    far=next(e for e in events if e['kind']=='separation' and e.get('collider')=='rival_racket'
             and o['far_contact']['time']<=e['time']<=b['time'])
    if source:
        aborted=next((e['time'] for e in events if source['time']<e['time']<stop and e['kind'] in ('bounce','net','contact')),stop)
        path=launch_native(flight,source,aborted)
        match=anchored(path,sent,far['time'])
        v=classify(path,match,h)
    else:
        match=None; v=dict(coverage='no_table_separation_before_contact_or_end',low='unknown')
    after=None
    landing=None
    if h:
        done=next((e['time'] for e in events if e['kind'] in ('bounce','contact','net','point')
              and e['time']>h['time']),float('inf'))
        after=next((e for e in events if e.get('collider')=='learner_racket' and e['kind']=='separation' and
               h['time']<e['time']<done),None)
        last=next((e['time'] for e in events if e['kind']=='contact' and e['side']==-1 and e['time']>h['time']),float('inf'))
        if o['near_landed']:
            landing=next(e for e in events if e['kind']=='legal_return' and e['side']==1 and h['time']<e['time']<last)
    pay=bool(o['near_landed']); outcome='paid' if pay else 'touch_fault' if h else 'no_touch'
    rec=dict(source=filecode,id=row['shot']['id'],leg=leg,opening=leg==0,incoming_key=arrival(events,o),
             outcome=outcome,verdict_low_touch=bool(h and h['ball'][2]<HEIGHT),
             contact_center_xyz=h['ball'] if h else None,contact_surface_xyz=h['location'] if h else None,
             paddle_center=h['racket'] if h else None,near_contact_time_s=h['time'] if h else None,
             incoming_at_contact=h['incoming'] if h else None,
             separation_velocity=after['velocity'] if after else None,
             paid_landing_xyz=landing['location'] if landing else None,
             later_powered_reply=pay and any(q['leg']==leg+1 for q in row['placements']['delivered']),
             table_separation=source,pre_touch_anchor=match,flight=v,
             near_actions= None,
             all_contact_low_prefix_at_archived_pose=bool(h and sent.get('pre_touch') and h['ball'][2]<HEIGHT and sent['pre_touch'][2]<HEIGHT))
    near_start=max(0,o['far_contact']['step']-1)
    near_stop=h['step'] if h else len(row['actions'])
    # Commands remain in the source tapes, with byte-digested ranges here.
    rec['near_actions']=dict(from_tick=near_start,to_tick=near_stop,sha256=digest_json(row['actions'][near_start:near_stop]))
    rec['_commands']=row['actions'][near_start:near_stop]
    return rec


def summary(rows):
    kinds=Counter(q['outcome'] for q in rows)
    low=[q for q in rows if q['verdict_low_touch']]
    by=defaultdict(Counter)
    for q in low:
        x,y,z=q['contact_center_xyz']; g='left' if x<-.30 else 'right' if x>.30 else 'middle'
        by[g][q['outcome']]+=1
    full=[q for q in rows if q['flight']['low']=='throughout']
    prefix=[q for q in rows if q['flight']['low']=='observed_prefix_only']
    return dict(legal=len(rows),actual_outcome=dict(kinds),strict_low_touch=dict(Counter(q['outcome'] for q in low)),
        strict_low_center_below_but_surface_above=sum(q['contact_surface_xyz'][2]>=HEIGHT for q in low),
        strict_low_surface_below_but_center_above=sum(q['contact_surface_xyz'][2]<HEIGHT<=q['contact_center_xyz'][2]
                   for q in rows if q['contact_surface_xyz'] is not None),
        low_world_space_bands=dict(by),native_low_contact_inside_depth=dict(Counter(q['outcome'] for q in low if DEEP<=q['contact_center_xyz'][1]<=FRONT)),
        low_paid_with_legal_powered_reply=sum(q['later_powered_reply'] for q in low),
        matched_reconstruction=sum(bool(q['pre_touch_anchor'] and q['pre_touch_anchor']['matched']) for q in rows),
        full_interval_low_visible_outcomes=dict(Counter(q['outcome'] for q in full)),
        safe_low_prefix_outcomes=dict(Counter(q['outcome'] for q in prefix)),
        safe_low_prefix_and_strict_low_touch=dict(Counter(q['outcome'] for q in prefix if q['verdict_low_touch'])),
        contact_below_point98=dict(Counter(q['outcome'] for q in low if q['contact_center_xyz'][2]<.98)),
        path_coverage=dict(Counter(q['flight']['coverage'] for q in rows)),
        combined_depth_and_height_history=[*Counter((q['flight']['coverage'],q['flight']['low']) for q in rows).items()])


def by_identity(rows):
    idx=defaultdict(list)
    for q in rows:
        idx[q['incoming_key']].append(q)
    groups=[]
    for key,qs in idx.items():
        hits=[q for q in qs if q['verdict_low_touch']]; paid=[q for q in hits if q['outcome']=='paid']
        full=any(q['flight']['low']=='throughout' for q in qs)
        agree=[]
        for i,p in enumerate(paid):
            for o in paid[i+1:]:
                n=min(len(p['_commands']),len(o['_commands']))
                delta=np.max(np.abs(np.array(p['_commands'][:n])-np.array(o['_commands'][:n]))) if n else 0.
                dp=float(np.linalg.norm(np.array(p['paddle_center'])-o['paddle_center']))
                time=abs(p['near_contact_time_s']-o['near_contact_time_s'])
                if delta>1e-8 and (dp>=.002 or time>=.002):
                    agree.append(dict(roles=[p['source'],o['source']],max_precontact_command_difference=float(delta),
                                      measured_paddle_center_difference_m=dp,measured_contact_clock_difference_s=time))
        groups.append(dict(key=key,id=qs[0]['id'],roles=len(qs),full_low_with_observation_in_at_least_one_role=full,
                           any_true_low_contact=bool(hits),any_true_low_paid=bool(paid),distinct_earned_motions=agree,
                           actual_outcomes=sorted({q['outcome'] for q in qs}), variants=qs))
    return groups


def run():
    p0=Path('artifacts/tt307_carried_transfer/protocol.json'); ready=_read(p0)['ready']
    rows=[];src={}; by={}
    with centered(ready),closing(opponent.arena()) as a:
        flight=a.partner.flight
        for name,roles in ROLES.items():
            for role in roles:
                path=Path('artifacts')/name/f'{role}.json.gz'; d=_read(path); code=name.split('_')[0]+'/'+role
                src[str(path)]=_hash(path); local=[]
                for r in d['rows']:
                    o=r['placements']['delivered']; cap={q['leg']:q for q in r.get('tt278',())}
                    if len(o)!=r['score']['opponent'] or sum(q['near_landed'] for q in o)!=r['score']['learner']:
                        raise ValueError('Dropped a legal incoming ball')
                    for q in o:
                        local.append(process_offer(r,q,cap.get(q['leg'],{}),code,flight))
                rows.extend(local); by[code]=summary(local)
                print(code,len(local),by[code]['strict_low_touch'],by[code]['matched_reconstruction'],
                      by[code]['full_interval_low_visible_outcomes'],flush=True)
    groups=by_identity(rows)
    counts=Counter(); outcome_groups=defaultdict(Counter); openings=set()
    for g in groups:
        counts['exact_unique_incoming']+=1;counts['exact_incoming_with_more_than_one_role']+=g['roles']>1
        counts['uniquely_realized_low_contact']+=g['any_true_low_contact']
        counts['unique_paid_low_contact']+=g['any_true_low_paid']
        counts['unique_proven_full_low_ingress']+=g['full_low_with_observation_in_at_least_one_role']
        counts['confirmed_distinct_motions_on_same_low_paid_ball']+=bool(g['distinct_earned_motions'])
        if g['any_true_low_contact']:
            if any(q['opening'] and q['outcome']=='paid' and q['verdict_low_touch'] for q in g['variants']):
                openings.add(g['id'])
            outcome_groups['contact']+={o:1 for o in g['actual_outcomes']}
        if g['full_low_with_observation_in_at_least_one_role']:
            outcome_groups['full_low']+={o:1 for o in g['actual_outcomes']}
    probes=[q['pre_touch_anchor'] for q in rows if q['pre_touch_anchor'] and q['pre_touch_anchor']['matched']]
    calibration=dict(observed_anchors=len(rows),matching_anchors=len(probes),
                     max_xyz_error_m=max(q['position_error_m'] for q in probes),
                     max_velocity_error_mps=max(q['velocity_error_mps'] for q in probes),
                     matching_independent_intersections=sum(q['crossing_checks'] for q in probes),
                     max_xyz_error_at_independent_crossing_m=max(q['worst_crossing_position_error_m'] or 0. for q in probes))
    for q in rows:
        del q['_commands']
    counts['distinct_releases_with_low_paid_openings']=len(openings)
    result=dict(sources=src,depth_interval_y_m=[FRONT,DEEP],contact_ball_center_z_strictly_below_m=HEIGHT,
            maximum_sample_z_separation_margin_m=Z_CLEARANCE,matched_real_anchor_position_m=POSITION_TOL,
            matched_real_anchor_velocity_mps=SPEED_TOL,calibration=calibration,all_observations=summary(rows),per_role=by,
            deduplicated_counts=dict(counts),distinct_outcomes_for_exact_incoming={k:dict(c) for k,c in outcome_groups.items()},
            low_paid_opening_release_ids=sorted(openings),identity_groups=groups)
    ROOT.mkdir(exist_ok=True,parents=True); _write(ROOT/'results.json.gz',result)
    print('pooled',result['all_observations'],counts,outcome_groups,flush=True)


if __name__=='__main__':
    run()
