"""Paired native replays of a signed left-wing ranking inside TT1365."""

from collections import Counter
from contextlib import contextmanager
from math import atan2, ceil, degrees, dist
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt1185_switch_audit as line
from . import tt1225_height_wings as wings
from . import tt1365_reactive_spin as spin
from . import tt1521_replies as paired
from . import tt1640_signed_partner as audit
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1660_left_wing')
PLAN = ROOT / 'protocol.json'
W = paired.W
BOUNCE_SCALES = dict(x=.24, depth=.25, pace=.90, angle=15., rise=1.)


def prefer(reference, legal_wing, leg, counts):
    """Decorate only the existing TT1365 candidate rank on the assigned left leg."""
    def evaluate(p, target, req, departure, flight, depth):
        result = reference(p, target, req, departure, flight, depth)
        if result is None or req['leg'] != leg or target[0] > -audit.WIDE:
            return result
        loss, forecast = result
        counts['qualified'] += 1
        certified = legal_wing(flight, 'left')
        if certified is not None:
            counts['left_certified'] += 1
            forecast = dict(forecast, left_wing_certificate=certified)
        return (certified is None, loss), forecast
    return evaluate


def design():
    ROOT.mkdir(exist_ok=True)
    summary = _read(audit.ROOT / 'summary.json')
    ledger = audit.ROOT / 'receipts.json.gz'
    if _hash(ledger) != summary['receipts']:
        raise ValueError('TT1640 receipts changed')
    rows = [r for r in _read(ledger) if r['target'][0] <= -audit.WIDE] + summary['failures']
    cases = []
    for r in rows:
        path = str(audit.ARTIFACTS / audit.PANELS[r['panel']] / f"prior-{r['game']:02}.json.gz")
        cases.append(dict(source=path, sha256=summary['pins'][path], panel=r['panel'],
                          point=r['point'], leg=r['leg'], launch=r['launch'], target=r['target']))
    modules = (spin, spin.S, wings, audit, paired, W, line)
    paths = [Path(__file__), ledger, audit.ROOT / 'summary.json']
    paths += [Path(m.__file__) for m in modules] + [Path(c['source']) for c in cases]
    pins = {str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in paths}
    if any(pins[c['source']] != c['sha256'] for c in cases):
        raise ValueError('Assigned prefix changed')
    plan = dict(pins=pins, cases=cases, bounce_scales=BOUNCE_SCALES,
                method='Every archived earnest x<=-.40 request in TT1640, including the '
                'known miss. Match the same signed near prefix through the physical award, '
                'target and incoming ball/carriage. Hold the near references thereafter. '
                'On this leg only, rank a TT1225 signed left certificate ahead of other '
                'TT1365 verified brush candidates and preserve the original scalar rank '
                'within each group. Same brush draw, proposals, search budget and fallback. '
                'Measure native far strike, near legal bounce, timed signed patch, fixed '
                'line, post-bounce variation and clearance. Retain failures and unknown '
                'crossings. Use the two matched roles for every assigned case.')
    if PLAN.exists() and _read(PLAN) != plan:
        raise ValueError('Existing protocol differs from proposed enrollment')
    _write(PLAN, plan)
    return plan


@contextmanager
def instrument(a, leg, trace):
    previous = a._contacts

    def record(incoming):
        previous(incoming)
        if a._last_hitter == -1 and a.rival_returns == leg + 1 and a._received_bounce:
            trace.append([float(a.data.time), *a.ball, *a.velocity])

    with patch.object(a, '_contacts', record):
        yield


def clip(events, delivery, trace):
    bounce = delivery['near_bounce']['time']
    far = delivery['far_contact']['time']
    leave = next(e for e in events if e['kind'] == 'separation' and e.get('collider') == 'rival_racket'
                 and far <= e['time'] < bounce)
    stop = delivery['near_contact'] or next((e for e in events if e['kind'] == 'point'), None)
    stop_time = stop['time'] if stop else float('inf')
    table = next((e for e in events if e['kind'] == 'separation' and e.get('collider') == 'table'
                  and bounce <= e['time'] < stop_time), None)
    path = np.asarray([r for r in trace if table and table['time'] <= r[0] < stop_time]).reshape(-1, 7)
    path[:, 0] -= leave['time']
    return path, leave, table


def bounce_values(delivery, table):
    bx, by, _ = delivery['near_bounce']['ball']
    vx, vy, vz = table['velocity']
    return dict(x=bx, depth=-by, pace=-vy, angle=degrees(atan2(vx, -vy)), rise=vz)


def receive(a, placements, leg, trace):
    delivery = placements['delivered'][leg]
    previous = placements['delivered'][leg - 1]
    path, leave, table = clip(a.events, delivery, trace)
    timing = dict(far_strike_interval_s=delivery['far_contact']['time'] - previous['far_contact']['time'])
    at = audit.target_crossing(path, -1.4) if len(path) else None
    if at:
        timing['bounce_to_140_s'] = float(at[0] + leave['time'] - delivery['near_bounce']['time'])
    aim = audit.target_crossing(path, placements['requested'][leg]['target'][1]) if len(path) else None
    timed = wings.special(path, 'left')
    transition = list(line.offers(dict(placements=placements)))[leg]
    delta, spin_change = None, None
    if table:
        last = next(e for e in a.events if e['kind'] == 'separation' and e.get('collider') == 'table'
                    and e['time'] >= previous['near_bounce']['time'])
        before, after = bounce_values(previous, last), bounce_values(delivery, table)
        delta = {k: after[k] - before[k] for k in BOUNCE_SCALES}
        spin_change = dist(last['spin'], table['spin'])
    return dict(delivery=delivery, flight=path.tolist(), timed_left=timed, at_aim=aim, at_140=at,
                signed_bounce_delta=delta, spin_change_rad_s=spin_change,
                bounce_multiple=sum(abs(delta[k]) >= s for k, s in BOUNCE_SCALES.items()) >= 2 if delta else None,
                line_transition=transition, **timing)


def reissue(a, clearance, pt, leg, candidate):
    a.launch(pt['shot'], card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    W.guarded(a, clearance)
    contacts, trace = [], []
    stamp = pt['counted_times'][leg - 1]
    controls = ceil(stamp / a.control_dt - 1e-8)
    hold = np.zeros(len(a.joints))
    with (instrument(a, leg, trace), W.contact_observer(a, contacts),
          patch.object(spin, 'evaluate', candidate)):
        for i in range(controls + 360):
            action = np.asarray(pt['actions'][i]) if i < controls else hold
            _, _, done, timeout, _ = a.exchange(action, W.motor.MP.FAR_COMMAND)
            if timeout:
                raise ValueError('Native replay timed out')
            if done or trace and (a._last_hitter == 1 or a.ball[1] < -1.90):
                break
        else:
            raise ValueError('Targeted physical reply did not resolve')
    W.verify_clearance(a)
    clearance = a.clearance_result()
    if clearance['samples'] <= 0 or clearance['penetration_samples']:
        raise ValueError('Native collision audit did not pass')
    if len(contacts) != sum(e['kind'] == 'contact' for e in a.events) or any(
            (v['side'] == -1) != (v['player'] == W.CARRIAGE) for v in contacts):
        raise ValueError('Incorrect contact attribution')
    prefix = [e for e in pt['events'] if e['time'] <= stamp]
    prefix_digest = digest_json(prefix)
    if prefix_digest != digest_json(a.events[:len(prefix)]):
        raise ValueError(f'Replay changed native prefix {pt["card"]["id"]}:{leg}')
    placements = a.point_placements()
    request = placements['requested'][leg]
    recorded = pt['placements']['requested'][leg]
    keys = ('target', 'time_s', 'carriage', 'observed_ball', 'observed_incoming', 'observed_spin')
    if any(digest_json(request[k]) != digest_json(recorded[k]) for k in keys):
        raise ValueError('The assigned physical request did not match the archive')
    earned = W.native_stats(a.events, truncated=not done)
    if earned['near'] != leg:
        raise ValueError('Near payout diverged from the selected native award')
    real = len(placements['delivered']) > leg
    if earned['answered'] != leg - 1 + real:
        raise ValueError('Physical reply and independent referee disagree')
    result = receive(a, placements, leg, trace) if real else None
    return dict(prefix=prefix_digest, actions=digest_json(pt['actions'][:controls]),
                controls=i + 1, prefix_controls=controls, request=request, events=list(a.events[len(prefix):]),
                contacts=contacts, clearance=clearance, reply=result, native=earned)


def compare(a, clearance, case):
    pt = _read(Path(case['source']))['points'][case['point']]
    leg = case['leg']
    if pt['card']['id'] != case['launch'] or pt['placements']['requested'][leg]['target'] != case['target']:
        raise ValueError('Reassigned case')
    start = process_time()
    counts = Counter()
    plain = spin.evaluate
    roles = {}
    for name, rank in [('ordinary', plain), ('preference', prefer(plain, wings.special, leg, counts))]:
        with spin.enabled(a):
            roles[name] = reissue(a, clearance, pt, leg, rank)
    old, new = roles.values()
    if (old['prefix'], old['actions']) != (new['prefix'], new['actions']):
        raise ValueError('Signed command prefix changed between conditions')
    previous = pt['placements']['delivered']
    if bool(old['reply']) != (len(previous) > leg):
        raise ValueError('Original reply presence did not reproduce')
    if old['reply'] and any(digest_json(old['reply']['delivery'][k]) != digest_json(previous[leg][k])
                            for k in ('far_contact', 'near_bounce')):
        raise ValueError('Original powered strike and near bounce did not reproduce')
    selected_left = bool(new['request'].get('preview', {}).get('left_wing_certificate'))
    impact_changed = old['reply'] is not None and new['reply'] is not None and (
        old['reply']['delivery']['far_contact'] != new['reply']['delivery']['far_contact'])
    if not selected_left and any(old[k] != new[k] for k in ('request', 'events', 'native', 'reply')):
        raise ValueError('Absent a signed candidate, the fallback physically changed')
    return dict(case=case, roles=roles, evaluated=dict(counts), selected_left=selected_left,
                impact_changed=impact_changed, cpu_s=process_time() - start)


def summarize(rows):
    result = {}
    for label in ('ordinary', 'preference'):
        replies = [r['roles'][label]['reply'] for r in rows if r['roles'][label]['reply']]
        line_replies = [r for r in replies if r['line_transition']['v']]
        result[label] = dict(answers=len(replies), awards=len(rows), timed_left=sum(bool(r['timed_left']) for r in replies),
                             left_at_140=sum(r['at_140'] is not None and r['at_140'][1] <= -audit.WIDE for r in replies),
                             left_aim=sum(r['at_aim'] is not None and r['at_aim'][1] <= -audit.WIDE for r in replies),
                             bounce_multiple=sum(r['bounce_multiple'] is True for r in replies),
                             line_multiple=sum((r['line_transition']['n'] or 0) >= 2 for r in replies),
                             line_known=len(line_replies), pace_mps=line.quant([r['line_transition']['v']['pace'] for r in line_replies]),
                             strike_interval_s=line.quant([r['far_strike_interval_s'] for r in replies]),
                             bounce_to_140_s=line.quant([r.get('bounce_to_140_s') for r in replies]),
                             spin_change_rad_s=line.quant([r['spin_change_rad_s'] for r in replies]))
    return dict(roles=result, selected_left=sum(r['selected_left'] for r in rows),
                changed_impacts=sum(r['impact_changed'] for r in rows))


def run(limit):
    start = process_time()
    plan = _read(PLAN)
    if any(_hash(Path(p)) != digest for p, digest in plan['pins'].items()):
        raise ValueError('Trial inputs changed')
    ledger = ROOT / 'paired.json.gz'
    document = _read(ledger) if ledger.exists() else dict(protocol=_hash(PLAN), rows=[])
    if document['protocol'] != _hash(PLAN):
        raise ValueError('Cached pairs have a different trial protocol')
    rows = document['rows']
    if [r['case'] for r in rows] != plan['cases'][:len(rows)]:
        raise ValueError('Cached pairs do not form the checked assignment prefix')
    ready = _read(paired.G.S.C.NEAR.source.PLAN)['ready']
    with (paired.G.S.C.speed.fast_court(), W.court(ready) as (a, clearance),
          paired.R.N.T.course(a), paired.G.S.C.NEAR.local.partner.enabled([])):
        a.max_steps = 1000000
        for case in plan['cases'][len(rows):limit]:
            row = compare(a, clearance, case)
            rows.append(row)
            _write(ledger, document)
            print(case['launch'], case['leg'], row['evaluated'], row['selected_left'], row['impact_changed'],
                  [bool(r['reply']) for r in row['roles'].values()], round(row['cpu_s'], 2), flush=True)
    _write(ROOT / 'summary.json', dict(protocol=_hash(PLAN), pairs=_hash(ledger),
                                      complete=len(rows) == len(plan['cases']), cases=len(rows),
                                      **summarize(rows), cpu_s=process_time()-start))
    print(summarize(rows), flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'design':
        design()
    else:
        run(int(sys.argv[2]))
