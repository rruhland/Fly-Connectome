"""Measure whether four fixed corrections pay on nearby physical table-tennis receives."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
import os
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np

from . import tt573_expanded_course as expanded
from . import tt587_motor_discovery as discovery
from . import tt590_continuation_course as continuation
from . import tt596_optical_motor_search as search
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json


ROOT = Path('artifacts/tt601_movement_transfer')
PLAN = ROOT / 'protocol.json'
A = expanded.A
DRAW = A.DRAW
SEED = 6011211
JITTER = .035
DRAW_SCALE = np.array([.020, .040, .040, .25])
CPU_PER_CORE = 150
DONOR_FIELDS = ('cut', 'actual_suffix', 'events', 'placements', 'target', 'public_suffix')


def neighboring_request(card, leg, offset, seeds):
    """Choose a real draw near a small lateral request shift, without playing it."""
    center = np.asarray(DRAW(card, leg))
    desired = center + [offset, 0., 0., 0.]
    draws = np.asarray([DRAW(dict(card, reply_seed=int(seed)), leg) for seed in seeds])
    shifts = draws[:, 0] - center[0]
    eligible = (np.sign(shifts) == np.sign(offset)) & (abs(shifts) >= .012) & (abs(shifts) <= .075)
    if not eligible.any():
        raise ValueError(f'No lateral request near {card["id"]}/{leg} offset {offset}')
    distance = np.where(eligible, np.sum(((draws - desired) / DRAW_SCALE) ** 2, axis=1), np.inf)
    best = int(distance.argmin())
    return dict(seed=int(seeds[best]), target=draws[best].tolist(), intended_lateral_m=offset,
                request_delta=(draws[best] - center).tolist())


def archive_trial(path):
    outer = _read(Path(path))
    return outer.get('trial', outer)


def seal():
    if PLAN.exists():
        return check()
    old_search = _read(search.PLAN)['cases']
    old_continuation = _read(continuation.PLAN)['train']
    old_expanded = _read(expanded.PLAN)['practice']
    donors = []
    for idx, sample in ((6, 1), (11, 1)):
        case = old_search[idx]
        source = search.path(idx, 'warm', sample)
        donors.append(dict(case=case, kind='two_phase', law=_read(source)['theta'], source=str(source)))
    case = old_continuation[22]
    source = continuation.ROOT / 'pass1-22-plus.json.gz'
    prior = _read(source)
    if prior['initial_w_sha'] != digest_json(continuation.NULL.tolist()):
        raise ValueError('TT590 donor had an additional learned field')
    donors.append(dict(case=case, kind='two_phase', law=prior['probe_plus'], source=str(source)))
    case = old_expanded[53]
    source = expanded.dest(case, 9)
    donors.append(dict(case=case, kind='projected', law=_read(source)['intent'], source=str(source)))
    controls = [old_search[idx] for idx in (5, 9)]
    cases = []
    rng = np.random.default_rng(SEED)
    for item in [*(d['case'] for d in donors), *controls]:
        if item['leg'] < 1 or item['point'] != 0 or item['origin_role'] not in ('tt553', 'stock'):
            raise ValueError('Expected a later receipt from a literal TT553 point')
        case = dict(item)
        donor = next((d for d in donors if d['case']['id'] == case['id']), None)
        original = A.grade_record(case['origin'], case['point'])
        old_target = A.receipts.pair_result(original, case['leg'])
        if old_target['legal'] != (donor is None):
            raise ValueError('Donor stock fault or paid control changed')
        if donor and not archive_trial(donor['source'])['target']['powered']:
            raise ValueError('Expected an actually powered donor correction')
        case['index'] = len(cases)
        case['fields'] = ([case['id']] if donor else
                          [d['case']['id'] for d in donors if d['case']['width'] == case['width']])
        case['variants'] = {'center': None}
        # The paid controls use one lateral direction each. Each failed donor uses both.
        directions = (-1, 1) if donor else ((-1,) if case['width'] == 'compact' else (1,))
        seeds = rng.integers(1, 2**30, size=2048)
        for direction in directions:
            case['variants']['left' if direction < 0 else 'right'] = neighboring_request(
                original['card'], case['leg'], direction * JITTER, seeds)
        cases.append(case)

    fields = {str(d['case']['id']): {k: v for k, v in d.items() if k != 'case'} for d in donors}
    files = [Path(__file__), Path(A.__file__), Path(A.roi.__file__), Path(A.S.C.NEAR.local.partner.__file__),
             Path(A.skill.P.__file__), A.skill.P.TRAIN, A.skill.MODEL, Path(discovery.__file__),
             Path(expanded.T.__file__), expanded.PLAN, Path(continuation.__file__), continuation.PLAN,
             search.PLAN, *(Path(c['origin']) for c in cases), *(Path(d['source']) for d in donors)]
    out = dict(schema='tt601-frozen-later-motor-field-transfer', cases=cases, fields=fields, seed=SEED,
               pins={str(f): _hash(f) for f in files},
               cpu_seconds_per_core=CPU_PER_CORE, response_cap=A.RESPONSE_CAP,
               design='Four earlier TT553-failed later receipts with actually powered fixed corrections. '
                      'Two signed new TT478 draws each. Two proven TT553-paid later roots receive both '
                      'same-width corrections on their original ball and one new draw per root. The '
                      'earlier signed path and physical events through the originating near stroke must '
                      'match. Retain unoffered, indistinguishable, distant and invalid flights. No reselection.',
               neighborhood='Physical near bounce displacement must be at most .12 m and velocity '
                            'change at most 1.25 m/s. Both below .005 m and .10 m/s respectively '
                            'means the different request did not materially perturb the received ball.',
               outcomes='Stock and field share a reached physical cut. Grade current legality, an '
                        'actual powered reply, and actual next legality under TT553. Departure optics '
                        'and signed deltas are diagnostic. No separate service, search, fitting or qualification.')
    ROOT.mkdir(parents=True, exist_ok=True)
    _write(PLAN, out)
    return out


def check():
    plan = _read(PLAN)
    for path, expected in plan['pins'].items():
        if _hash(Path(path)) != expected:
            raise ValueError(f'TT601 pinned source changed: {path}')
    return plan


def event_prefix(events, through):
    return digest_json([event for event in events if event['time'] <= through + 1.e-9])


def variant_snapshot(case, original, request):
    """Run literal TT553 up to the first camera-confirmed cue after the altered far strike."""
    arena, resources = A.S.M.WORLD[0]
    wide, rig, stride, lo, hi = resources
    card, shot = original['card'], original['shot']
    arena.launch(shot, card=card)
    arena.partner.reset(seed=card['seed'])
    eye = A.roi.observer(rig, arena.control_dt, False, wide)
    pupil, phase = A.skill.P.Player('learned'), A.phase_player()
    ref = np.asarray(_read(A.S.C.NEAR.source.PLAN)['ready']).copy()
    previous = arena.joints.copy()
    prior_hit = original['placements']['delivered'][case['leg'] - 1]['near_contact']
    prefix_boundary = prior_hit['step']
    old_prefix = event_prefix(original['events'], prior_hit['time'])
    commands = []
    far_contacts = 0
    before_contact = True
    start = process_time()
    for tick in range(min(arena.max_steps, case['late'] + 90)):
        q = arena.joints.copy()
        _, x, _, _, _ = eye.step(tick, wide, q)
        u = pupil.command(x, q, ref, stride, lo, hi)
        phase.command(x, q, ref, stride, lo, hi)
        if tick < prefix_boundary and u.tolist() != original['actions'][tick]:
            return None, dict(reason='pre_variation_signed_prefix_mismatch', tick=tick)
        if far_contacts == case['leg'] + 1 and before_contact and x is not None and x[4] < -.85 and phase.prior.age == 0:
            placements = arena.point_placements()
            earlier = event_prefix(arena.events, prior_hit['time'])
            actual_requests = [v for v in placements['requested'] if v['leg'] == case['leg']]
            if earlier != old_prefix:
                return None, dict(reason='pre_variation_native_prefix_mismatch', tick=tick,
                                  native_prefix_sha256=earlier, expected_prefix_sha256=old_prefix)
            if len(actual_requests) != 1 or list(actual_requests[0]['target']) != request['target']:
                return None, dict(reason='wrong_realized_request', requests=actual_requests)
            snapshot = dict(plant=A.State(arena), helpers=A.freeze_helpers(),
                            camera=deepcopy(eye.camera.prior), vision=deepcopy(eye.base, {id(rig): rig}),
                            pupil=deepcopy(pupil), color=arena.model.geom_rgba.copy(), card=card, shot=shot,
                            cut=dict(t=tick, x=x.tolist(), q=q.tolist(), ref=ref.tolist(), u=u.tolist(),
                                     prev=previous.tolist(), feature=A.public_feature(x, q, ref, u, previous).tolist(),
                                     prefix=digest_json(commands)), prefix_s=process_time() - start)
            return snapshot, dict(prefix_controls=prefix_boundary, native_prefix_sha256=earlier,
                                  prefix_sha256=digest_json(commands[:prefix_boundary]),
                                  request=actual_requests[0])
        commands.append(u.tolist())
        _, _, done, capped, info = arena.exchange(u, A.S.MP.FAR_COMMAND)
        ref = np.clip(ref + stride * u, lo, hi)
        previous = q
        for event in info['events']:
            if event['kind'] == 'contact' and event['side'] == -1:
                far_contacts += 1
            elif event['kind'] == 'contact' and event['side'] == 1 and far_contacts == case['leg'] + 1:
                before_contact = False
        if done or capped or not before_contact:
            break
    observed_prefix = event_prefix(arena.events, prior_hit['time'])
    if observed_prefix != old_prefix:
        reason = 'pre_variation_native_prefix_mismatch'
    else:
        reason = 'no_public_cue_before_contact' if far_contacts >= case['leg'] + 1 else 'no_far_contact'
    return None, dict(reason=reason, far_contacts=far_contacts, events=arena.events,
                      native_prefix_sha256=observed_prefix, expected_prefix_sha256=old_prefix,
                      recorded_requests=arena.point_placements()['requested'], cpu_s=process_time() - start)


class TracedField:
    def __init__(self, field, snapshot, calibrated):
        if field['kind'] == 'two_phase':
            self.feedback = discovery.Feedback(field['law'])
        else:
            self.feedback = expanded.T.Motor(snapshot, field['law'], calibrated)
        self.trace = []

    def __call__(self, unused, x, q, ref, stride, lo, hi, u, previous):
        send = self.feedback(unused, x, q, ref, stride, lo, hi, u, previous)
        self.trace.append(dict(base=u.tolist(), issued=send.tolist(), delta=(send[:5] - u[:5]).tolist()))
        return send


def center_stock_mismatches(case, stock, original):
    if not stock.get('target') or not stock.get('scorable'):
        return ['scorable']
    tick = stock['cut']['t']
    comparisons = dict(actions=stock['actual_suffix'] == original['actions'][tick:tick + len(stock['actual_suffix'])],
                       events=stock['events'] == original['events'][:len(stock['events'])],
                       target=stock['target'] == A.receipts.pair_result(original, case['leg']))
    return [key for key, same in comparisons.items() if not same]


def donor_mismatches(row, archived):
    if 'public_suffix' in archived:
        return [key for key in DONOR_FIELDS if row[key] != archived[key]]
    # TT590 archived the rest of the full point. Our probe stops at the next award.
    return [key for key in ('cut', 'target', 'events', 'actual_suffix')
            if row[key] != (archived[key][:len(row[key])] if key in ('events', 'actual_suffix') else archived[key])]


def flight_delta(center, varied):
    position = np.asarray(varied['location']) - center['location']
    velocity = np.asarray(varied['velocity']) - center['velocity']
    return dict(bounce_delta_m=position.tolist(), bounce_distance_m=float(np.linalg.norm(position)),
                bounce_velocity_delta_m_s=velocity.tolist(), velocity_distance_m_s=float(np.linalg.norm(velocity)))


def perturbation_status(metrics):
    position, velocity = metrics['bounce_distance_m'], metrics['velocity_distance_m_s']
    if position < .005 and velocity < .10:
        return 'no_material_perturbation'
    if position > .12 or velocity > 1.25:
        return 'outside_local_neighborhood'
    return 'local'


def probe(case, variant, plan, calibrated):
    start = process_time()
    original = A.grade_record(case['origin'], case['point'])
    request = case['variants'][variant]
    center = request is None
    leg = case['leg']
    row = dict(protocol=_hash(PLAN), id=case['id'], width=case['width'], label=variant, leg=leg,
               assigned_fields=case['fields'], request=request, fields={})

    def draw(card, index):
        return tuple(request['target']) if not center and index == leg else DRAW(card, index)

    def finish(status):
        return dict(row, status=status, cpu_s=process_time() - start)

    with (patch.object(A, 'DRAW', draw), patch.object(A.S.M.C.core, 'draw', draw),
          A.S.C.NEAR.local.partner.enabled([])):
        if center:
            snapshot = A.snapshot(case)
            if snapshot is None:
                return finish('no_original_cue')
            row['prefix'] = dict(prefix_controls=snapshot['cut']['t'], prefix_sha256=snapshot['cut']['prefix'])
        else:
            snapshot, row['prefix'] = variant_snapshot(case, original, request)
            if snapshot is None:
                return finish(row['prefix']['reason'])

        stock = A.branch(case, 'zero', None, {}, snapshot)
        row['stock'] = stock
        if center:
            mismatches = center_stock_mismatches(case, stock, original)
            row['original_stock_mismatches'] = mismatches
            if mismatches:
                return finish('original_stock_replay_mismatch')
        target = stock.get('target')
        if not target or not target['incoming']:
            return finish('stock_no_playable_delivery')
        if stock['unresolved']:
            return finish('stock_unresolved')
        actual_case = dict(case, arrival=target['incoming'])
        stock['scorable'] = True
        if not center:
            nominal_bounce = original['placements']['delivered'][leg]['near_bounce']
            actual_bounce = stock['placements']['delivered'][leg]['near_bounce']
            row['perturbation'] = flight_delta(nominal_bounce, actual_bounce)
            row['perturbation']['status'] = perturbation_status(row['perturbation'])
            if row['perturbation']['status'] != 'local':
                return finish(row['perturbation']['status'])

        for field_id in case['fields']:
            field = plan['fields'][str(field_id)]
            motor = TracedField(field, snapshot, calibrated)
            with patch.object(A.skill, 'direct', motor):
                trial = A.branch(actual_case, 'paired', None, {'paired': None}, snapshot)
            if [v['issued'] for v in motor.trace] != trial['actual_suffix'][:len(motor.trace)]:
                raise ValueError('Correction trace differs from actual native signed commands')
            delta = np.asarray([v['delta'] for v in motor.trace])
            exact = trial.get('target') is not None and trial['target']['incoming'] == target['incoming']
            exact = bool(exact and trial['cut'] == stock['cut'])
            replay = donor_mismatches(trial, archive_trial(field['source'])) if center and field_id == case['id'] else None
            row['fields'][str(field_id)] = dict(
                trial=trial, trace=motor.trace, exact_incoming_and_cut=exact, donor_replay_mismatches=replay,
                material_clocks=int(np.sum(np.max(abs(delta), axis=1) >= .025)) if delta.size else 0,
                added_rms=float(np.sqrt(np.mean(delta ** 2))) if delta.size else 0.)
    return finish('center' if center else 'local')


def result_path(case, label):
    return ROOT / f'{case["index"]:02d}-{label}.json.gz'


def read_receipt(path):
    row = _read(path)
    if row['protocol'] != _hash(PLAN):
        raise ValueError(f'Wrong TT601 receipt: {path}')
    return row


def play(core):
    plan = check()
    os.sched_setaffinity(0, {core})
    cpu_start, wall_start = process_time(), perf_counter()
    A.S.C.worker([core])
    calibrated = _read(A.skill.MODEL)
    clock = ROOT / f'clock-{core}.json'
    before = _read(clock)['cpu_s'] if clock.exists() else 0.
    try:
        for case in plan['cases']:
            if case['index'] % 2 != core:
                continue
            original_verified = True
            for label in case['variants']:
                path = result_path(case, label)
                if path.exists():
                    row = read_receipt(path)
                elif not original_verified:
                    row = dict(status='failed_original_replay', protocol=_hash(PLAN), id=case['id'],
                               label=label, fields={}, assigned_fields=case['fields'])
                    _write(path, row)
                else:
                    if before + process_time() - cpu_start >= CPU_PER_CORE:
                        print(f'TT601 core {core} reached the registered CPU budget', flush=True)
                        return
                    row = probe(case, label, plan, calibrated)
                    _write(path, row)
                if label == 'center':
                    original_verified = row['status'] == 'center' and not any(
                        outcome['donor_replay_mismatches'] for outcome in row['fields'].values())
                print('TT601', row['id'], label, row['status'],
                      {key: value['trial'].get('target') for key, value in row['fields'].items()}, flush=True)
    finally:
        _write(clock, dict(core=core, cpu_s=before + process_time() - cpu_start,
                           wall_s=perf_counter() - wall_start))


def compare(stock, field):
    trial = field['trial']
    if not field['exact_incoming_and_cut'] or not trial['scorable']:
        return 'unscorable'
    if not stock['legal'] and trial['target']['legal']:
        return 'save'
    if stock['legal'] and not trial['target']['legal']:
        return 'spoil'
    return 'both_paid' if stock['legal'] else 'both_fault'


def report():
    plan = check()
    rows = []
    for case in plan['cases']:
        for label in case['variants']:
            path = result_path(case, label)
            row = read_receipt(path) if path.exists() else dict(status='not_run', fields={})
            stock = row.get('stock', {}).get('target')
            outcomes = {}
            for field in case['fields']:
                test = row['fields'].get(str(field))
                if test is None:
                    outcomes[str(field)] = dict(comparison='unscorable')
                    continue
                outcomes[str(field)] = dict(comparison=compare(stock, test), target=test['trial']['target'],
                                            outgoing=test['trial']['departure'], added_rms=test['added_rms'],
                                            material_clocks=test['material_clocks'],
                                            donor_replay_mismatches=test['donor_replay_mismatches'])
            rows.append(dict(id=case['id'], width=case['width'], leg=case['leg'], label=label,
                             root_kind='donor' if str(case['id']) in plan['fields'] else 'paid_control',
                             status=row['status'], source=str(path), stock=stock,
                             stock_outgoing=row.get('stock', {}).get('departure'),
                             original_stock_mismatches=row.get('original_stock_mismatches'),
                             perturbation=row.get('perturbation'), outcomes=outcomes))
    slices = {}
    for name in ('donor', 'paid_control'):
        for labels in ('center', 'jitter'):
            cohort = [row for row in rows if row['root_kind'] == name and (row['label'] == 'center') == (labels == 'center')]
            counts = Counter(outcome['comparison'] for row in cohort for outcome in row['outcomes'].values())
            slices[f'{name}_{labels}'] = dict(counts=counts, root_variants=len(cohort))
    clocks = [_read(ROOT / f'clock-{core}.json') for core in (0, 1) if (ROOT / f'clock-{core}.json').exists()]
    result = dict(protocol=_hash(PLAN), status=Counter(row['status'] for row in rows), slices=slices,
                  cpu_s=sum(clock['cpu_s'] for clock in clocks), workers=clocks, rows=rows)
    _write(ROOT / 'results.json', result)
    print('TT601', result['status'], slices, 'CPU seconds', result['cpu_s'], flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('command', choices=('seal', 'play', 'report'))
    cli.add_argument('--core', type=int, choices=(0, 1), default=0)
    args = cli.parse_args()
    if args.command == 'play':
        play(args.core)
    elif args.command == 'report':
        report()
    else:
        plan = seal()
        print('TT601 sealed', _hash(PLAN), [(c['id'], c['width'], c['leg']) for c in plan['cases']], flush=True)
