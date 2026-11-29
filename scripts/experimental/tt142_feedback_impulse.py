"""Check whether two paid/missed tapes support one continuous relative motor residual."""

import argparse
from pathlib import Path
from time import process_time

import numpy as np

from . import tt124_contact_curriculum as common
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt142_feedback_impulse')
PLAN, OUT = ROOT / 'protocol.json', ROOT / 'comparison.json'
PAID = Path('artifacts/tt135_paid_exploration/practice.json.gz')
RECALL = Path('artifacts/tt132_sensor_action_recall')
ARCHIVES = (PAID, RECALL/'aligned-source.json.gz', RECALL/'ordinary-source.json.gz')
PHASE = np.array([.04, .08, .12, .16, .20, .24])
MIN_COS = .65
MIN_PATH_COS = .50
mpc, school, course = common.mpc, common.school, common.course


def paired():
    x = next(row for row in _read(PAID)['trials'] if row['id']==3431 and row['round']==0)
    j = x['arms']
    yield x['card'], j['stock'], j['schedule'], 0
    yes, no = map(_read, ARCHIVES[1:])
    if yes['cards'] != no['cards']:
        raise ValueError('Ordinary and paid experiment assignments changed')
    yield no['cards'][0], no['rows'][0], yes['rows'][0], 1


def stamp(a, b):
    return next((i for i, (x,y) in enumerate(zip(a['actions'],b['actions'])) if x!=y), None)


def offer(row, leg):
    own = row['placements']['delivered'][leg]
    touch = own['near_contact']
    if touch is None:
        raise ValueError('The source contrast requires two actual native contacts')
    k, separation = next((k,e) for k,e in enumerate(row['events']) if e['kind']=='separation'
        and e.get('collider')=='learner_racket' and e['time']>=touch['time'])
    following = next((e for e in row['events'][k+1:] if 'contact' in e['kind']), None)
    return own, touch, separation, following


def freeze():
    decisions = []
    for card, old, good, leg in paired():
        of, _, _, _ = offer(old, leg)
        ok, _, _, _ = offer(good, leg)
        first = stamp(old,good)
        if not (old['shot']==good['shot'] and of['far_contact']==ok['far_contact'] and of['near_bounce']==ok['near_bounce']
                and first>of['far_contact']['step'] and ok['near_landed'] and not of['near_landed']):
            raise ValueError('Expected a paid/missed paired arrival and same issued prefix')
        decisions.append(dict(id=card['id'], leg=leg, split=first))
    picked = (*ARCHIVES, course.OPTIC, mpc.BANK.with_suffix('.json'))
    data = dict(schema='tt142-relative-feedback-eligibility-1', pairs=decisions,
                input_sha256={str(p):_hash(p) for p in picked}, phase_s=PHASE.tolist(),
                min_impulse_cos=MIN_COS, min_path_cos=MIN_PATH_COS,
                stop='Do not advance to a live feedback residual if fewer than three shared public closing clocks, a signed relative motor-effect cosine below 0.50, an achieved outgoing-impulse difference cosine below 0.65, or camera-only estimates fail to resolve the signs in both cases. This screens a shared effect, not distinct differentially gated motor axes. No changes to original commands in the screen.',
                scope='Blind to source ID at actuation. Candidate timing would come from relative ball/estimated blade closing, recomputed from causal RGB, proprioception and calibrated kinesthetic Jacobian. Paired native contacts are used only to adjudicate genuine evidence and delimit the replay. No absolute stroke or future score reaches any actor.')
    ROOT.mkdir(exist_ok=True,parents=True)
    if PLAN.exists() and _read(PLAN)!=data:
        raise ValueError('Changing sealed physical contrast')
    _write(PLAN,data)
    print('sealed paired physical effects',decisions,flush=True)


def unit(v):
    g = np.linalg.norm(v)
    return None if g<=1e-9 else np.asarray(v)/g


def frame(v):
    # Longitudinal axis is opposite incoming horizontal velocity. Gravity
    # supplies a shared vertical reference, not a fixed contact location.
    forward = unit(-np.r_[v[:2],0.])
    if forward is None:
        raise ValueError('Incoming horizontal flight unavailable')
    up = np.array([0.,0.,1.])
    return np.stack((np.cross(forward,up),forward,up))


def cosine(a,b):
    n = np.linalg.norm(a)*np.linalg.norm(b)
    return None if n<=1e-9 else float(np.sum(a*b)/n)


def collision_change(row):
    """Correct the world-frame difference for unequal observed arrival time."""
    a, b = [row[k] for k in ('lost','paid')]
    changing_in = np.asarray(b['native_incoming']) - np.asarray(a['native_incoming'])
    return np.asarray(row['relative_delta_velocity']) - frame(np.asarray(a['native_incoming'])) @ changing_in


def extract(a, cam, rig, card, row, leg):
    ready = a._arm_ids[1][2]
    of, touch, separation, subsequent = offer(row,leg)
    a.launch(row['shot'],card=card)
    a.partner.reset(seed=card['seed'])
    eye = mpc.Vision(rig,a.control_dt,raw=True)
    eye.eye = mpc.LearnedOptics(eye.eye,course.OPTIC)
    model = mpc.BladeIK(a)
    lower = of['far_contact']['step'] + 3
    upper = min(len(row['actions']), separation['step']+19)
    previous = a.joints.copy()
    seen = []
    for t, u in enumerate(row['actions'][:upper]):
        q = a.joints.copy()
        rgb = cam.capture() if t%2==0 else None
        x = mpc.observed(eye,t,rgb,q)
        if t>=lower and x is not None:
            p,n,linear,angular = model.pose(q[:5],jacobian=True)
            v = linear @ ((q-previous)[:5]/a.control_dt)
            denominator = -float((x[3:]-v) @ n)
            gap = float((x[:3]-p)@n)
            clock = (gap-.024) / denominator if gap>.024 and denominator>.7 and x[4]<-.9 else None
            seen.append(dict(t=t, x=x.tolist(), q=q.tolist(), ref=a.data.ctrl[ready].tolist(),
                clock=clock if clock is None or clock<.8 else None, gap=gap,
                linear=linear.tolist(), angular=angular.tolist()))
        previous = q
        a.exchange(u,mpc.FAR_COMMAND)
    events = [e for e in row['events'] if e['time']<=a.data.time+1e-8]
    if school.digest_json(a.events)!=school.digest_json(events):
        raise ValueError('Original control replay changed physical events')
    end_clock = min(separation['time']+.18, float('inf') if subsequent is None else subsequent['time'])
    # Diagnostic acceptance window uses actual native first separation and
    # next contact to check whether public feedback was actually available.
    # A controller would not be given either evaluator value.
    available = [f for f in seen if separation['time'] < f['t']*a.control_dt < end_clock and f['x'][4]>.75]
    outbound = None if not available else dict(ticks=[f['t'] for f in available], velocity=np.median([f['x'][3:] for f in available],axis=0).tolist())
    return dict(controls=upper, native_events_sha256=school.digest_json(events), frames=seen, optical_outgoing=outbound,
                native_outgoing=separation['velocity'], native_incoming=touch['incoming'], native_touch=touch['step'])


def mode(receipt, old, won, start, stride, final):
    choices = []
    old_rates, won_rates = np.asarray(old['actions']),np.asarray(won['actions'])
    for f in receipt['frames']:
        j, phase = f['t'], f['clock']
        if phase is None or not start<=j<final or not 0.020<=phase<=.32:
            continue
        # Compact field of the achieved signed difference in commanded joint
        # rates. Mapping is local at the actually measured losing posture.
        # The director remains in actuator joint coordinates when issued.
        du = (won_rates[j]-old_rates[j])[:5]*stride[:5]/mpc.DT
        J, A = np.asarray(f['linear']), np.asarray(f['angular'])
        basis = frame(np.asarray(f['x'][3:]))
        direction = np.r_[basis @ (J@du), .12*basis @ (A@du)]
        choices.append(dict(t=j, clock=phase, direction=direction.tolist(), issued_rate_change=du.tolist()))
    z = np.asarray([f['clock'] for f in choices])
    values = np.asarray([f['direction'] for f in choices]).reshape(-1,6)
    # Smooth recomputation in the observed relative closing phase, with no
    # extension to unsupported phases or learned absolute joint angles.
    centers = []
    for phase in PHASE:
        w = np.maximum(0.,1.-abs(z-phase)/.038)
        centers.append(np.average(values,axis=0,weights=w).tolist() if np.count_nonzero(w)>=2 else None)
    return choices, centers


def compare():
    plan = _read(PLAN)
    if any(_hash(Path(n))!=v for n,v in plan['input_sha256'].items()):
        raise ValueError('Changed source action receipt or optic model')
    ready = np.asarray(_read(mpc.BANK.with_suffix('.json'))['ready'])
    all_rows = []
    with school.enabled(),mpc.centered(ready):
        a = mpc.arena()
        cam,rig,stride,*_ = mpc.resources(a)
        try:
            for (card,old,won,leg),case in zip(paired(),plan['pairs'],strict=True):
                if card['id']!=case['id'] or leg!=case['leg']:
                    raise ValueError('Pair order changed')
                start = process_time()
                a0,a1 = (extract(a,cam,rig,card,r,leg) for r in (old,won))
                fr = frame(np.asarray(a0['native_incoming']))
                effect = fr @ (np.asarray(a1['native_outgoing'])-np.asarray(a0['native_outgoing']))
                sensed = [r['optical_outgoing'] for r in (a0,a1)]
                optical = fr @ (np.asarray(sensed[1]['velocity'])-np.asarray(sensed[0]['velocity'])) if all(sensed) else None
                taken, curve = mode(a0,old,won,case['split'],stride,min(a0['native_touch'],a1['native_touch']))
                all_rows.append(dict(case=case, lost=a0, paid=a1, difference_samples=taken, curve=curve,
                      relative_delta_velocity=effect.tolist(), observed_delta_velocity=None if optical is None else optical.tolist(),
                      optical_actual_cosine=None if optical is None else cosine(effect,optical),cpu_s=process_time()-start))
                print(card['id'], 'samples',len(taken),'relative physical delta',effect,'optical',optical,flush=True)
        finally:
            cam.renderer._gl_context.make_current()
            cam.close()
            a.close()
    a,b = all_rows
    delta = cosine(np.asarray(a['relative_delta_velocity']),np.asarray(b['relative_delta_velocity']))
    shared = [(x,y) for x,y in zip(a['curve'], b['curve'],strict=True) if x is not None and y is not None]
    path = cosine(np.ravel([x for x,_ in shared]),np.ravel([y for _,y in shared])) if shared else None
    gate = len(shared)>=3 and delta is not None and delta>=MIN_COS and path is not None and path>=MIN_PATH_COS
    gate &= all(z['optical_actual_cosine'] is not None and z['optical_actual_cosine']>=MIN_COS for z in all_rows)
    collision = [collision_change(z) for z in all_rows]
    for z, change in zip(all_rows, collision, strict=True):
        z['relative_delta_collision_velocity_change'] = change.tolist()
    detail=dict(protocol=_hash(PLAN), pair_delta_cos=delta, common_phase_bins=len(shared), motor_field_cos=path,
                physical_replay_controls=sum(z['lost']['controls'] + z['paid']['controls'] for z in all_rows),
                advances=gate, rows=all_rows, pair_collision_velocity_change_cos=cosine(*collision))
    _write(OUT,detail)
    print({k:v for k,v in detail.items() if k!='rows'},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('seal','compare'))
    (freeze if p.parse_args().mode=='seal' else compare)()
