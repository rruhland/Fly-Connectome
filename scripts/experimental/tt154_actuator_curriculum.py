"""Test whether force-limited stock swings justify a dynamic donor curriculum."""
import argparse
from contextlib import contextmanager
from math import ceil
from pathlib import Path
from time import process_time
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt38_joint_mpc as mpc
from .tt19_view_full_game import digest_json
from .tt25_arm_replay import NOMINAL_NO_LOAD
from .tt37_opponent_audit import guarded
from .tt41_shallow_grip import GripClearance
from .tt4_transfer_trial import _hash, _read, _write
from .tt54_training_speedups import enabled
from .tt55_midline_margin import physical_contacts

ROOT = Path('artifacts/tt154_actuator_curriculum')
SOURCE = Path('artifacts/tt111_fresh_continuation/live-192.json.gz')
PLAN = ROOT/'mechanism.protocol.json'
OUT = ROOT/'mechanism.json.gz'
FACTOR = 1.25
PLANE = -1.53


def deep(line):
    x, y, z = line['xyz']
    vx, vy, vz = line['velocity']
    if vy >= 0 or y < PLANE:
        raise ValueError('Missing upstream inbound measurement')
    run = PLANE-y
    t = run/(.98*vy)
    return x+vx/vy*run, z+vz*t-4.905*t*t


def roster():
    doc = _read(SOURCE)
    if len(doc['rows']) != 192:
        raise ValueError('Different full archived stock course')
    pool = []
    for i, (card, row) in enumerate(zip(doc['cards'], doc['rows'], strict=True)):
        for offer in row['placements']['delivered']:
            if not offer.get('receive_line'):
                continue
            x, z = deep(offer['receive_line'])
            pool.append(dict(i=i, release=card['id'], leg=offer['leg'], x=x, z=z,
                             touched=bool(offer['near_contact']), paid=bool(offer['near_landed']),
                             incoming_sha256=digest_json([offer['far_contact'], offer['near_bounce']])))
    center = [r for r in pool if abs(r['x']) < .1 and r['z'] < 1.]
    assert len(center) == 49 and sum(r['touched'] for r in center) == 6 and not any(r['paid'] for r in center)
    cases = [dict(r, group='low_touch') for r in center if r['touched']]
    ids = {r['release'] for r in cases} | {9254, 10085, 6500, 3256, 7494}
    for label, pred in (
        ('low_miss', lambda r: r in center and not r['touched'] and r['leg'] <= 3 and r['x'] < -.025 and r['z'] < .97),
        ('low_miss', lambda r: r in center and not r['touched'] and r['leg'] <= 3 and r['x'] > .025 and r['z'] < .97),
        ('low_miss', lambda r: r in center and not r['touched'] and r['leg'] <= 3 and abs(r['x']) <= .025 and r['z'] < .975),
        ('low_miss', lambda r: r in center and not r['touched'] and r['leg'] <= 3 and abs(r['x']) <= .025 and r['z'] < .96),
        ('paid_wing', lambda r: r['paid'] and r['leg'] <= 2 and abs(r['x']) > .12 and r['z'] < 1.),
        ('paid_center', lambda r: r['paid'] and r['leg'] <= 2 and abs(r['x']) < .10 and 1.04 < r['z'] < 1.10),
    ):
        q = next(r for r in pool if r['release'] not in ids and pred(r))
        cases.append(dict(q, group=label))
        ids.add(q['release'])
    p = dict(schema='tt154-actuator-mechanism-v1', source=str(SOURCE), source_sha256=_hash(SOURCE),
             ready=doc['ready'], stall_torque_factor=FACTOR, cases=cases, exact_plane_m=PLANE,
             rule='All six touched center lows from the full192 under common-plane classification, first distinct lower '
             'untouched fills by preset geometry and at most three prior rally legs, first paid wing and center controls. '
             'Compare identical issued normalized commands after exact far separation. One torque envelope factor on '
             'five near positioning actuators only, no speed/slew/joint range or other native alteration. Turn it off '
             'once the first near racket separation occurs. No new far aim, no image-based actor or new stock wins from '
             'this evaluator-only mechanical screen. Use stock CAD and exact reference tape, not modeled legality.')
    ROOT.mkdir(parents=True, exist_ok=True)
    if PLAN.exists() and _read(PLAN) != p:
        raise ValueError('Existing mechanism docket differs')
    if not PLAN.exists():
        _write(PLAN, p)
    return p, doc


@contextmanager
def monitor(a, arm_tick, factor, max_time):
    """Observe the actuated substep, not its stale pre-solve force."""
    axes = a._arm_ids[1][2][:5]
    geom = a._racket_ids[1]
    m, d = a.model, a.data
    aero, contacts = a._aerodynamics, a._contacts
    dofs = a._near_dofs[:5]
    nominal = m.actuator_forcerange[axes].copy()
    samples = []
    crossings = []
    on = False
    active = False
    qdot0 = bounds = before = None
    seen = 0

    def pre():
        nonlocal active, qdot0, bounds, before
        aero()
        if a.steps < arm_tick or d.time > max_time:
            active = False
            return
        active = True
        qdot0 = d.qvel[dofs].copy()
        before = a.ball.copy()
        if on:
            m.actuator_forcerange[axes] *= factor
        bounds = m.actuator_forcerange[axes].copy()

    def post(incoming):
        nonlocal on, seen
        contacts(incoming)
        if not active:
            return
        p = a.ball.copy()
        rate = d.qvel[dofs].copy()
        force = d.actuator_force[axes].copy()
        normal = d.geom_xmat[geom].reshape(3, 3)[:, 2].copy()
        center = d.geom_xpos[geom].copy()
        twist = np.empty(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, geom, twist, 0)
        samples.append(np.r_[d.time, a.steps, float(on), qdot0, rate, force, bounds.T.ravel(), p,
                             center, normal, twist])
        if before[1] > PLANE >= p[1] and incoming[1] < 0:
            u = (PLANE-before[1])/(p[1]-before[1])
            b = before+u*(p-before)
            crossings.append(dict(time=float(d.time-m.opt.timestep*(1-u)), p=b.tolist()))
        for e in a.events[seen:]:
            if e['kind'] == 'separation' and e.get('collider') == 'learner_racket':
                on = False
        seen = len(a.events)

    def begin():
        nonlocal seen, on
        seen = len(a.events)
        on = factor != 1.

    if not a.motor_envelope or not np.all(m.actuator_forcelimited[axes]):
        raise ValueError('Expected the original centered motors and active torque envelope')
    with patch.object(a, '_aerodynamics', pre), patch.object(a, '_contacts', post):
        yield begin, samples, crossings
    if not np.array_equal(m.actuator_forcerange[axes], nominal):
        raise ValueError('Unrestored nominal torque caps')


def exposure(samples, arm, stop):
    m = samples[(samples[:, 0] > arm+1.e-8)&(samples[:, 0] <= stop+1.e-8)]
    if len(m) < 10:
        raise ValueError('No sampled native receiving window')
    before, after, force = m[:, 3:8], m[:, 8:13], m[:, 13:18]
    cap = np.where(force >= 0., m[:, 23:28], -m[:, 18:23])
    clipped = (cap > 1.e-7)&(np.abs(force) >= .99*cap)
    motive = force*before > 0.
    return dict(samples=len(m), clipped_fraction=np.mean(clipped, axis=0).tolist(),
                clipped_motoring_fraction=np.mean(clipped&motive, axis=0).tolist(),
                above_90pct_no_load_fraction=np.mean(np.abs(after) > .90*NOMINAL_NO_LOAD, axis=0).tolist(),
                max_rate=np.max(np.abs(after), axis=0).tolist(),
                max_torque=np.max(np.abs(force), axis=0).tolist())


def trial(a, clearance, r, c, case, factor):
    target = r['placements']['delivered'][case['leg']]
    far = next(e for e in r['events'] if e.get('collider') == 'rival_racket' and e['kind'] == 'separation'
               and e['time'] > target['far_contact']['time']-1.e-8)
    tick = ceil(far['time']/a.control_dt-1.e-7)
    cut = tick*a.control_dt
    next_legs = r['placements']['delivered'][case['leg']+1:case['leg']+2]
    stop = next_legs[0]['near_bounce']['step']+1 if next_legs and next_legs[0].get('near_bounce') else len(r['actions'])
    a.launch(r['shot'], card=c)
    a.partner.reset(seed=c['seed'])
    # Common immutable controls are replayed exactly and every native event is
    # checked. Full geometry distances are needed on every solver step of the
    # intervened suffix, not again on pre-fork minutes of identical controls.
    a.sample_clearance(False)
    hits = []
    with physical_contacts(a, hits), monitor(a, tick, factor, target['near_bounce']['time']+.67) as (begin, rows, actual):
        for k, u in enumerate(r['actions'][:stop]):
            if k == tick:
                guarded(a, clearance)
                begin()
            a.exchange(u, mpc.FAR_COMMAND)
            if a.terminated or a.truncated:
                break
    events = a.events.copy()
    upto = [e for e in r['events'] if e['time'] <= a.data.time+1.e-8]
    exact = digest_json(upto) == digest_json(events)
    incoming_end = target['near_bounce']['time']
    prefix = digest_json([e for e in events if e['time'] <= incoming_end+1.e-8])
    if prefix != digest_json([e for e in r['events'] if e['time'] <= incoming_end+1.e-8]):
        raise ValueError('Far stroke or near landing changed')
    if factor == 1. and (not exact or k+1 != stop):
        raise ValueError('Stock replay changed')
    contacts = [h for h in hits if h['side'] == 1 and h['time_s'] > cut]
    first = contacts[0] if contacts else None
    finish = next((e['time'] for e in events if e['kind'] == 'contact' and e['side'] == -1 and
                   e['time'] > incoming_end), float(a.data.time))
    near = [e for e in events if e['time'] > incoming_end and e['time'] < finish+1.e-8]
    departure = next((e for e in near if e.get('collider') == 'learner_racket' and e['kind'] == 'separation'), None)
    score = next((e for e in near if e['kind'] == 'legal_return' and e['side'] == 1), None)
    if factor == 1. and bool(score) != case['paid']:
        raise ValueError('Stock legal score changed')
    clear = a.clearance_result()
    if clear['samples'] != round((a.data.time-cut)/a.model.opt.timestep):
        raise ValueError('CAD did not sample every physical substep')
    clear['audited_from_s'] = cut
    if factor == 1. and clear['penetration_samples']:
        raise ValueError('Original CAD differs')
    if first is not None and actual:
        actual = [e for e in actual if e['time'] < first['time_s']]
    s = np.asarray(rows)
    m0 = target['near_contact']
    focus = m0['time'] if m0 else actual[0]['time'] if actual else target['near_bounce']['time']+.20
    result = dict(factor=factor, incoming=prefix, exact_stock=exact, actual_plane=actual, event_sha256=digest_json(events),
                  armed_at=cut, control_ticks=k+1, armed_substeps=int(np.sum(s[:, 2] != 0)), near=first,
                  separation=departure, score=score, answered=bool(score and finish < a.data.time-1.e-8), clearance=clear,
                  full_window=exposure(s, cut, focus), last_120ms=exposure(s, max(cut, focus-.12), focus),
                  trace_schema=['time', 'tick', 'factor_is_armed', 'qdot_before_5', 'qdot_after_5', 'force_5',
                                'cap_lower_5', 'cap_upper_5', 'ball_xyz', 'blade_center_xyz', 'blade_normal_xyz',
                                'blade_twist_wxyz_vxyz'],
                  focus=focus, trace=s[::2].tolist())
    return result


def run():
    p, doc = roster()
    receipt = _read(OUT) if OUT.exists() else dict(protocol_sha256=_hash(PLAN), rows=[], cpu_s=0.)
    if receipt['protocol_sha256'] != _hash(PLAN):
        raise ValueError('Existing physical receipt no longer matches protocol')
    cpu, past = process_time(), receipt['cpu_s']
    with enabled(), mpc.centered(p['ready']):
        a = mpc.arena(width=64, height=48, detail='cad')
        try:
            clearance = GripClearance(a.model, stock=True)
            axes = a._arm_ids[1][2]
            receipt['axes'] = [a.model.actuator(int(i)).name for i in axes[:5]]
            receipt['motor'] = a.motor_audit()
            for case in p['cases'][len(receipt['rows']):]:
                r, c = doc['rows'][case['i']], doc['cards'][case['i']]
                before = trial(a, clearance, r, c, case, 1.)
                changed = trial(a, clearance, r, c, case, FACTOR)
                if before['incoming'] != changed['incoming']:
                    raise ValueError('Unmatched physical incoming')
                receipt['rows'].append(dict(case=case, stock=before, assist=changed))
                receipt.update(cpu_s=past+process_time()-cpu, complete=len(receipt['rows'])==len(p['cases']))
                _write(OUT, receipt)
                print(case['release'], case['group'], 'clipped motor', np.round(before['last_120ms']['clipped_motoring_fraction'],2),
                      'radii', *(round(1000*x['near']['radial_m'],1) if x['near'] else None for x in (before, changed)),
                      'scored', bool(before['score']), bool(changed['score']), flush=True)
        finally:
            a.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'mechanism'))
    {'freeze':roster, 'mechanism':run}[parser.parse_args().stage]()
