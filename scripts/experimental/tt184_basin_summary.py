"""Summarize actually issued TT184 actions, camera lead, physical contact and answer."""
import numpy as np

from . import tt184_basin_play as trial
from . import tt184_contact_basin_archive as analysis
from .tt4_transfer_trial import _hash, _read, _write

OUT=trial.setup.ROOT/'summary.json'


def tracking(r):
    trace=r['trace']
    stop=r['arrival_tick']
    clock={m['tick']:m for m in trace if m['current_corridor'] is not None}
    attained=[]
    for i,v in clock.items():
        j=i+trial.corridor.H
        if j>stop or j not in clock:continue
        plan=np.asarray(v['current_corridor']['target'])
        measured=np.asarray(clock[j]['current_corridor']['attained_now'])
        error=np.array([np.linalg.norm(v) for v in np.split(plan-measured,3)])
        attained.append(error.tolist())
    if not attained:return None
    return dict(observed_horizon_errors_m_nvec_mps=attained,median=np.median(attained,axis=0).tolist(),
                last=attained[-1],phase_ticks=len(trace),selected_source=[r['start']['tube_x'],r['start']['tube_height']])


def collapse(r):
    measured=r['offer']['receive_line']
    touch=r['hit_geometry']
    closest=r['closest_ball_blade']
    start=r['start']
    v=r['departure']
    future=r['actual_answer']
    prev=r['terminal']
    return dict(mode=r['mode'],legally_returned=r['native_return'],actually_answered=bool(future),
                achieved_contact=bool(touch),rim_mm=None if touch is None else 1000*touch['radial_m'],
                signed_alignment=None if touch is None else touch['face_alignment'],
                departure=None if v is None else v['velocity'],contact=None if touch is None else touch['time_s'],
                nearest_blade_mm=None if closest is None else 1000*closest['gap'],
                nearest_radial_mm=None if closest is None else 1000*closest['radial'],
                nearest_normal_mm=None if closest is None else 1000*closest['normal_gap'],
                projected_deep_xz=None if not measured else analysis.project(measured),
                lead_ms=None if start is None else 1000*trial.DT*(r['arrival_tick']-start['tick']),
                corrected_ticks=r['pre_contact_corrected'],fresh_corrected_exposures=r['corrected_exposures'],
                tracked=tracking(r),finished=r['finished'],near_bounce_s=r['offer']['near_bounce']['time'],
                terminal=dict(kind=prev['kind'],reason=prev.get('reason'),collider=prev.get('collider')),
                clearance=r['clearance'])


def report():
    p=_read(trial.OUT)
    q=_read(trial.WITNESSES) if trial.WITNESSES.exists() else None
    out=[]
    rescues=[]
    for c in p['cases']:
        rows=[collapse(r) for r in c['modes']]
        spec=c['spec'];typ=spec['type']
        a,b,f=rows
        if ((f['legally_returned'] and f['actually_answered']) and not
            (a['legally_returned'] or b['legally_returned']) and
            f['corrected_ticks']>=p['bound']['closed_min_updates']):
            rescues.append(typ)
        warm=c['attained_body_contrast']
        out.append(dict(release=spec['release'],leg=spec['leg'],type=typ,rows=rows,
                        q_difference_rad=None if warm is None else warm['q_norm'],
                        dq_difference_rad_s=None if warm is None else warm['dq_norm']))
    routine=[c for c in out if c['type']=='routine']
    routine_safe=len(routine)==2 and all(c['rows'][0]['actually_answered'] and
                        c['rows'][2]['actually_answered'] for c in routine)
    qualifies=bool(p.get('complete') and not p.get('invalid_cases') and routine_safe and q and q.get('complete') and
                   {'untouched','redraw'}<=set(rescues))
    if q is not None and q['held_sha256']!=_hash(trial.OUT):
        raise ValueError('Follow-on tape does not independently prove this comparison')
    payload=dict(held_sha256=_hash(trial.OUT),complete=p.get('complete',False),invalid=p.get('invalid_cases',[p['invalid']] if p.get('invalid') else []),
                 cpu_s=p['cpu_s'],native_rescue_groups=rescues,routine_preserved=routine_safe,
                 independently_answered=None if q is None else [(v['release'],v['mode']) for v in q['rows']],
                 qualifies=qualifies,rows=out)
    _write(OUT,payload)
    for c in out:
        print(c['release'],c['type'],[(r['legally_returned'],r['actually_answered'],
            None if r['rim_mm'] is None else round(r['rim_mm'],1),
            r['departure'],r['lead_ms'],r['corrected_ticks']) for r in c['rows']])
    return payload


if __name__=='__main__':
    report()
