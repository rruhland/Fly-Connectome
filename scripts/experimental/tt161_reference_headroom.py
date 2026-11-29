"""Audit reference command vs motor envelope on stock receiving tapes."""
import argparse
from pathlib import Path
from time import process_time

import numpy as np

from . import tt154_actuator_curriculum as t
from . import tt42_learning_course as course
from .tt145_two_clock import Admission
from .tt19_so101 import RATES

ROOT = Path('artifacts/tt161_reference_headroom')
PLAN = ROOT/'protocol.json'
OUT = ROOT/'reference.json'
OPTICAL = ROOT/'public-clock.json'
PACK = t.ROOT/'source-tapes.json.gz'
CMD_LIMIT = .8
DT = 1/60
FIXED = (10842, 14183, 8302, 9961, 6003, 15665, 12985)


def seal():
    p = dict(schema='tt161-reference-headroom-audit-v1',
             sources={str(f):t._hash(f) for f in (t.PLAN, t.OUT, PACK, course.OPTIC)},
             replay_releases=list(FIXED), reference_cap=CMD_LIMIT,
             same_five_axis_rated_slew_rad_s=float(RATES[0])*CMD_LIMIT,
             normalization_base_rad_s=float(RATES[0]), manufacturer_no_load_rad_s=t.NOMINAL_NO_LOAD,
             signed_force_cap_only_measured_not_changed=True,
             rule='Read all 12 archived exact physical TT154 stock windows, matching commands by the executed solver '
                  'control tick. Compare at-bound joint samples against their own signed motor torque cap and rate. '
                  'No less restrictive normalized commands. Independently replay ordinary 30 Hz RGB observations '
                  'on seven preselected release-distinct cases. Check speed/accuracy before first >.04 playing-axis '
                  'movement, then the existing public TT145 two-exposure gate. No new or modified motion. Last 120 ms '
                  'uses stock contact clock or actual uncontacted plane from immutable TT154. Early is everything before '
                  'this bin after exact archived far separation. Actual p/v is evaluator-only.')
    ROOT.mkdir(exist_ok=True, parents=True)
    if PLAN.exists() and t._read(PLAN)!=p:
        raise ValueError('Original reference audit docket changed')
    if not PLAN.exists():
        t._write(PLAN,p)
    return p


def reference(stock, actions):
    observed = np.asarray(stock['trace'])
    command = np.asarray(actions)[:, :5]
    assert np.max(np.abs(command))<=CMD_LIMIT+1.e-8
    tt = observed[:,0]
    at = observed[:,1].astype(int)
    vel, force = observed[:,3:8], observed[:,13:18]
    signed = np.where(force>=0., observed[:,23:28], -observed[:,18:23])
    motive = force*vel>0.
    torque_cap = (signed>1.e-7)&(np.abs(force)>=.99*signed)
    bound = np.abs(np.abs(command[at])-CMD_LIMIT)<1.e-8
    assert stock['armed_at'] < stock['focus']
    control_clock = DT*np.arange(len(command))
    w = (control_clock>=stock['armed_at']-1.e-8)&(control_clock<stock['focus']-1.e-8)
    first = np.flatnonzero(w&(np.max(np.abs(command),axis=1)>.04))[0]
    capped = np.flatnonzero(w&(np.max(np.abs(command),axis=1)>=CMD_LIMIT-1.e-8))
    def segment(window):
        rows = bound[window]
        speed = vel[window]
        effort = force[window]
        cap = torque_cap[window]
        motoring = motive[window]
        if not np.any(window):
            raise ValueError('Missing matched drive subsamples')
        return dict(solver_rows=int(window.sum()), any_reference_cap_ticks=len(np.unique(at[window][rows.any(1)])),
                    active_axis_samples=int(rows.sum()), active_at_torque_cap_samples=int((rows&cap).sum()),
                    active_at_motoring_cap_samples=int((rows&cap&motoring).sum()),
                    active_motoring_below_cap_samples=int((rows&~cap&motoring).sum()),
                    active_braking_at_torque_cap_samples=int((rows&cap&~motoring).sum()),
                    axis_active_samples=rows.sum(0).tolist(),
                    axis_active_at_motoring_cap=(rows&cap&motoring).sum(0).tolist(),
                    peak_abs_rate=np.max(np.abs(speed),axis=0).tolist(), max_abs_torque=np.max(np.abs(effort),axis=0).tolist())
    start = stock['armed_at']
    recent = stock['focus']-.120
    return dict(arm_tick=round(start/DT), focus=stock['focus'], first_move_tick=int(first),
                first_cap_tick=int(capped[0]) if len(capped) else None, cap_ticks_before_focus=len(capped),
                final=segment((tt>recent)&(tt<=stock['focus']+1.e-8)),
                early=segment((tt>start)&(tt<=recent)))


def refs():
    p = seal()
    prev = t._read(t.OUT)
    pack = t._read(PACK)
    records = []
    for case, q in zip(prev['rows'],pack['rows'],strict=True):
        if case['case'] != q['case']:
            raise ValueError('Changed archived action tape')
        records.append(dict(case=q['case'],**reference(case['stock'],q['source_row']['actions'])))
    t._write(OUT,dict(protocol=t._hash(PLAN),rows=records))
    return p,pack,records


def optics():
    p,pack,records = refs()
    result = t._read(OPTICAL) if OPTICAL.exists() else dict(protocol=t._hash(PLAN),rows=[],cpu_s=0.)
    if result['protocol'] != t._hash(PLAN):
        raise ValueError('Optical receipt disconnect')
    cpu, prior = process_time(), result['cpu_s']
    done = {r['release'] for r in result['rows']}
    with t.enabled(),t.mpc.centered(pack['ready']):
        a = t.mpc.arena()
        cam,rig,*_=t.mpc.resources(a)
        try:
            for rid in p['replay_releases']:
                if rid in done:
                    continue
                q = next(r for r in pack['rows'] if r['case']['release']==rid)
                r = next(r for r in records if r['case']['release']==rid)
                card,source = q['card'],q['source_row']
                a.launch(source['shot'],card=card)
                a.partner.reset(seed=card['seed'])
                eye = t.mpc.Vision(rig,a.control_dt,raw=True)
                eye.eye = t.mpc.LearnedOptics(eye.eye,course.OPTIC)
                gate = Admission()
                prior_usable, accepted = None, None
                seen = set()
                public = []
                for k, u in enumerate(source['actions']):
                    # Reproduce the actual ordinary image and encoder history.
                    x = t.mpc.observed(eye,k,cam.capture() if k%2==0 else None,a.joints)
                    stamp = eye.eye.latest.time if eye.eye.latest is not None else None
                    admitted = gate.check(k,x,stamp)
                    if k<r['arm_tick'] and admitted:
                        gate.used=False
                    if k>=r['arm_tick'] and x is not None and x[4]<-.9 and stamp is not None:
                        native = np.r_[a.ball,a.velocity]
                        pe = float(np.linalg.norm(x[:3]-native[:3]))
                        ve = float(np.linalg.norm(x[3:]-native[3:]))
                        fresh = abs(k*DT-stamp)<.007
                        if admitted and accepted is None:
                            accepted = k
                        if fresh and prior_usable is None:
                            prior_usable = k
                        if stamp not in seen or k<=r['first_move_tick'] or admitted:
                            public.append(dict(tick=k,stamp=stamp,public=x.tolist(),position_error=pe,
                                               velocity_error=ve,fresh=fresh,consistent=bool(admitted)))
                            seen.add(stamp)
                    a.exchange(u,t.mpc.FAR_COMMAND)
                    if k>=r['first_move_tick']+16:
                        break
                wanted = [e for e in source['events'] if e['time']<=a.data.time+1.e-8]
                if t.digest_json(wanted)!=t.digest_json(a.events):
                    raise ValueError('Standard optical replay changed the native prefix')
                best = next((f['tick'] for f in public if f['fresh'] and f['position_error']<.025
                            and f['velocity_error']<.50),None)
                result['rows'].append(dict(release=rid,group=q['case']['group'],armed=r['arm_tick'],
                     first_move=r['first_move_tick'],first_cap=r['first_cap_tick'],first_fresh=prior_usable,
                     first_strict_native_error=best,first_consistent_public=accepted,observations=public,
                     events_sha256=t.digest_json(wanted)))
                result.update(cpu_s=prior+process_time()-cpu,complete=len(result['rows'])==len(FIXED))
                t._write(OPTICAL,result)
                print(rid,'arming, move, cap, fresh, strict, agreed',
                      r['arm_tick'],r['first_move_tick'],r['first_cap_tick'],prior_usable,best,accepted,flush=True)
        finally:
            a.close()


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('refs','optics'))
    {'refs':refs,'optics':optics}[p.parse_args().stage]()
