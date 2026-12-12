"""Generate left-wing physical replies while retaining speed and shot changes."""

from collections import Counter
from math import atan2, degrees
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import tt1660_left_wing as pilot
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1720_fast_left')
CASES = ((3584, 1), (7204, 1), (12319, 2), (10825, 2), (2871, 3))
OFFSETS = ((0., 0.), (-.035, 0.), (-.065, .36), (-.055, .69))
PACE_TOLERANCE = .02
STRIKE_DELAY = .08


def line_values(state, depth):
    _, x, _, z, vx, vy, _ = state
    return dict(x=x, z=z, pace=-vy, angle=degrees(atan2(vx, -vy)), depth=depth)


def multiple(before, after, scales):
    return sum(int(abs(after[k] - before[k]) >= limit) for k, limit in scales.items()) >= 2


def previous(p, leg):
    arena = p.arena
    cross = arena.crossings.get(leg)
    if cross is None:
        return None
    bounce = next(e for e in reversed(arena.events) if e['kind'] == 'legal_return' and e['side'] == -1)
    table = next(e for e in arena.events if e['kind'] == 'separation' and e.get('collider') == 'table'
                 and e['time'] >= bounce['time'])
    old = pilot.bounce_values({'near_bounce': bounce}, table)
    return old, line_values([0., *cross['xyz'], *cross['velocity']], old['depth'])


def candidate_values(p, departure, flight):
    cross = pilot.audit.target_crossing(flight, -1.10)
    if cross is None:
        return None
    native = pilot.spin.S.bounce(p.flight, departure, half_width=p.arena.table_half_width,
                                half_length=p.arena.table_half_length)
    post = p.flight.path(*departure, 1, bounced=False, horizon=.98)
    if native is None or not len(post):
        return None
    bounce = pilot.bounce_values({'near_bounce': {'ball': native}}, {'velocity': post[0, 4:7]})
    return bounce, line_values(cross, bounce['depth'])


def eligible(before, after, incumbent):
    pre_bounce, pre_line = before
    bounce, line = after
    return (line['pace'] >= incumbent - PACE_TOLERANCE
            and multiple(pre_bounce, bounce, pilot.BOUNCE_SCALES)
            and multiple(pre_line, line, pilot.line.SCALES))


def staged(ordinary, leg, trials):
    spin = pilot.spin

    def choose(p, target, position, velocity, now, short_ball):
        args = p, target, position, velocity, now, short_ball
        req = p.requests[-1]
        context = previous(p, leg) if req['leg'] == leg and target[0] <= -.40 else None
        if context is None:
            return ordinary(*args)

        def instrument(p, target, req, departure, flight, depth):
            assessed = base_evaluate(p, target, req, departure, flight, depth)
            if assessed is None:
                return None
            loss, forecast = assessed
            at_line = pilot.audit.target_crossing(flight, -1.10)
            return loss, dict(forecast, _tt1720_line_pace=None if at_line is None else -at_line[5])

        base_evaluate = spin.evaluate
        with patch.object(spin, 'evaluate', instrument):
            fallback, baseline_note = ordinary(*args)
        incumbent = baseline_note.pop('_tt1720_line_pace', None)
        if fallback is None or incumbent is None or not req.get('brush'):
            return fallback, baseline_note
        proposal, approximate = spin.B.proposals, spin.B.search.rank
        for dx, dv in OFFSETS:
            guide = target.copy()
            guide[0] += dx
            guide[3] += dv
            counts = Counter()

            def evaluate(p, target, req, departure, flight, depth):
                assessed = base_evaluate(p, target, req, departure, flight, depth)
                if assessed is None:
                    return None
                counts['qualified'] += 1
                cert = pilot.wings.special(flight, 'left')
                if cert is None:
                    return None
                counts['signed'] += 1
                values = candidate_values(p, departure, flight)
                if values is None:
                    return None
                counts['speed'] += int(values[1]['pace'] >= incumbent - PACE_TOLERANCE)
                counts['both_changes'] += int(multiple(context[0], values[0], pilot.BOUNCE_SCALES)
                                              and multiple(context[1], values[1], pilot.line.SCALES))
                if not eligible(context, values, incumbent):
                    return None
                counts['joint'] += 1
                loss, forecast = assessed
                return loss, dict(forecast, left_wing_certificate=cert, pressure_forecast=values,
                                  pressure_incumbent_pace=incumbent, proposal_offset=[dx, dv])

            with (patch.object(spin, 'evaluate', evaluate),
                  patch.object(spin.B, 'proposals', lambda p, w, target, brush: proposal(p, w, guide, brush)),
                  patch.object(spin.B.search, 'rank', lambda xyz, v, w, target: approximate(xyz, v, w, guide)),
                  patch.object(spin.B.search, 'base_search', lambda *args: (None, {}))):
                preferred, note = ordinary(*args)
            trials.append(dict(offset=[dx, dv], original_pace=incumbent, counts=dict(counts)))
            if preferred is not None and preferred.eta <= fallback.eta + STRIKE_DELAY:
                return preferred, note
        return fallback, baseline_note
    return choose


def audit_actual(base, trial):
    old, new = base['reply'], trial['reply']
    if not old or not new or not new['timed_left']:
        return False
    before, after = old['line_transition'], new['line_transition']
    if before['v'] is None or after['v'] is None:
        return False
    return (bool(new['bounce_multiple']) and (after['n'] or 0) >= 2
            and after['v']['pace'] >= before['v']['pace'] - PACE_TOLERANCE
            and new['far_strike_interval_s'] <= old['far_strike_interval_s'] + STRIKE_DELAY)


def run():
    start = process_time()
    sealed = pilot.ROOT / 'paired.json.gz'
    manifest = pilot.ROOT / 'summary.json'
    report = _read(manifest)
    if _hash(sealed) != report['pairs'] or not report['complete']:
        raise ValueError('Need completed TT1660 paired archive')
    index = {(r['case']['launch'], r['case']['leg']):r for r in _read(sealed)['rows']}
    spin, paired, W = pilot.spin, pilot.paired, pilot.W
    sources = [Path(__file__), Path(pilot.__file__), Path(spin.__file__), sealed, manifest]
    sources += [Path(index[k]['case']['source']) for k in CASES]
    pins = {str(p.resolve().relative_to(Path.cwd())): _hash(p) for p in sources}
    ROOT.mkdir(exist_ok=True)
    protocol = ROOT / 'protocol.json'
    plan = dict(pins=pins, cases=[list(k) for k in CASES], proposal_offsets=[list(x) for x in OFFSETS],
                pace_tolerance=PACE_TOLERANCE, strike_delay=STRIKE_DELAY,
                method='Reissue five earlier left requests, including two gains that cost variation. '
                'Seek a certified left brush flight with changes in two or more dimensions under '
                'both audits, fixed-line pace no more than .02 m/s below the original forecast '
                'and physical stroke interval no more than .08 s above. Try a restricted original '
                'search and three shifted proposal passes. Retain all TT1365 native checks and '
                'the original winner when the extra search has no admissible stroke. '
                'Measure actual results after the matched native award with the near arm held.')
    if protocol.exists() and _read(protocol) != plan:
        raise ValueError('Existing plan changed')
    _write(protocol, plan)
    rows = []
    receipt = ROOT / 'paired.json.gz'
    ready = _read(paired.G.S.C.NEAR.source.PLAN)['ready']
    with (paired.G.S.C.speed.fast_court(), W.court(ready) as (a, clearance),
          paired.R.N.T.course(a), paired.G.S.C.NEAR.local.partner.enabled([])):
        a.max_steps = 1000000
        for k in CASES:
            case = index[k]
            source = Path(case['case']['source'])
            if _hash(source) != case['case']['sha256']:
                raise ValueError('Changed historical prefix')
            pt = _read(source)['points'][case['case']['point']]
            trials = []
            adjusted = staged(spin.choose, k[1], trials)
            with patch.object(spin, 'choose', adjusted), spin.enabled(a):
                current = pilot.reissue(a, clearance, pt, k[1], spin.evaluate)
            base = case['roles']['ordinary']
            if any(base[n] != current[n] for n in ('prefix', 'actions', 'prefix_controls')):
                raise ValueError('Changed signed prefix')
            selected = bool(current['request'].get('preview', {}).get('pressure_forecast'))
            if not selected and any(digest_json(base[n]) != digest_json(current[n])
                                    for n in ('request', 'events', 'native', 'reply')):
                raise ValueError('Unselected original stroke changed')
            passed = selected and audit_actual(base, current)
            rows.append(dict(case=case['case'], trials=trials, ordinary=base, targeted=current,
                             selected=selected, actual_gate=passed))
            _write(receipt, rows)
            print(k, [r['counts'] for r in trials], selected, passed, bool(current['reply']), flush=True)
    _write(ROOT / 'summary.json', dict(protocol=_hash(protocol), pairs=_hash(receipt), cases=len(rows),
        replies=[sum(bool(r[k]['reply']) for r in rows) for k in ('ordinary', 'targeted')],
        selected=sum(r['selected'] for r in rows), actual_joint=sum(r['actual_gate'] for r in rows),
        cpu_s=process_time() - start))


if __name__ == '__main__':
    run()
