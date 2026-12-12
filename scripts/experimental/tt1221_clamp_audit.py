"""Census of static obstructions and matched control replays for the TT1220 guard."""
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from time import process_time

import numpy as np

from . import tt1015_incoming_coverage as incoming, tt1180_switch_partner as switch
from . import tt1181_switch_replay as history, tt1182_early_partner as early
from . import tt1188_switch_witness as witness, tt1220_clamp_guard as guard
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1221_clamp_audit')
GROUPS = {'1187': ('tt1187_switch_games', 'prior'), '1189': ('tt1189_early_games', 'prior'),
          '1203_prior': ('tt1203_fresh_switch', 'prior'), '1203_added': ('tt1203_fresh_switch', 'added')}


def inputs():
    files = {}
    points = {}
    for label, (name, role) in GROUPS.items():
        folder = ROOT.parent/name
        report, plan = folder/f'{role}.json', folder/'protocol.json'
        records = _read(report)
        files[str(report)], files[str(plan)] = _hash(report), _hash(plan)
        if len(records['files']) != 12 or records['protocol'] != _hash(plan):
            raise ValueError('Incomplete or mismatched live panel')
        for i, h in enumerate(records['files']):
            f = folder/f'{role}-{i:02}.json.gz'
            if _hash(f) != h:
                raise ValueError('Changed input')
            files[str(f)] = h
            game = _read(f)
            partner = early if label == '1189' else switch
            partner.check_game(game)
            for j, point in enumerate(game['points']):
                points[label, i, j] = point
    prior = history.ROOT/'replies.json.gz'
    if _hash(prior) != _read(history.ROOT/'summary.json')['replies']:
        raise ValueError('Changed historical probes')
    files[str(prior)] = _hash(prior)
    return files, points, _read(prior)


def classify(bounce, release, fixture, proof):
    if not fixture:
        return 'none'
    if not bounce or fixture['time'] < bounce['time']:
        return 'before_landing'
    if fixture['time'] == bounce['time']:
        return 'simultaneous_landing'
    if not release or fixture['time'] <= release['time']:
        return 'before_table_separation'
    return 'after_timed_patch' if proof else 'without_prior_patch'


def check_departure(detector, departure):
    """Run both the fast rejection path and the full stationary solver."""
    pv = [departure[k] for k in ('ball', 'velocity', 'spin')]
    args = (*map(np.asarray, pv), -1, False, .98)
    path = detector.original(*args, min_y=-1.86)
    guarded = detector.window(*args, min_y=-1.86)
    full = detector.collision(*pv, path[-1, 0]) if len(path) else None
    expected = path if not full else path[path[:, 0] < full['time'] - detector.dt/2]
    if not np.array_equal(expected, guarded):
        raise ValueError('Guard shortcut disagrees with full native collision check')
    return dict(departure=digest_json(pv), native_knots=len(path), retained_knots=len(guarded),
                collision=full, clipped=len(guarded) < len(path))


def live(detector, key, point):
    events = point['events']
    departures = [e for e in events if e['kind'] == 'separation' and e['collider'] == 'rival_racket']
    offers = point['placements']['delivered']
    if len(departures) != len(offers):
        raise ValueError('Account separately for any undelivered paddle departure')
    fixtures = [e for e in events if e['kind'] == 'fixture_contact']
    counted = 0
    for i, (d, departure) in enumerate(zip(offers, departures, strict=True)):
        b = d['near_bounce']
        if not d['far_contact']['time'] < departure['time'] < b['time']:
            raise ValueError('Invalid far departure order')
        stop = d['near_contact'] or next(e for e in events if e['kind'] == 'point')
        fixture = next((e for e in fixtures if departure['time'] <= e['time'] <= stop['time']), None)
        counted += int(bool(fixture))
        release = next((e for e in events if e['kind'] == 'separation' and e['collider'] == 'table'
                        and b['time'] < e['time'] < stop['time']), None)
        proof = None
        if release and stop['time']-release['time'] >= 1.5*detector.dt:
            row = dict(start=release, stop=stop, leave=departure['time'], launch=point['card']['id'], leg=i)
            path, _, _ = next(incoming.paths([row]))
            proof = switch.certificate(detector.partner, path)
        timing = classify(b, release, fixture, proof)
        checked = check_departure(detector, departure)
        hit = checked['collision']
        if fixture and fixture['collider'].startswith('tt29_clamp_'):
            if (not hit or hit['collider'] != fixture['collider'] or
                    abs(hit['time'] + departure['time'] - fixture['time']) > 1e-8 or
                    np.linalg.norm(np.subtract(hit['location'], fixture['location'])) > 1e-8):
                raise ValueError('Stationary model failed to reproduce observed obstruction')
        yield dict(source=list(key), leg=i, launch=point['card']['id'], bounce=b['location'],
                   fixture=fixture, timing=timing, actual_patch=proof,
                   earned=bool(i), touch=d['near_contact'] is not None, **checked)
    if counted != len(fixtures):
        raise ValueError('Unclassified fixture contact outside a far delivery')


def matched(a, points, rows):
    blocked, = [r for r in rows if r['timing'] == 'simultaneous_landing']
    key = tuple(blocked['source'])
    p = points[key]
    original = witness.replay(a, p, p['opening_count'])
    before = p['placements']['requested'][blocked['leg']]
    previous = before['preview']
    with guard.enabled(a) as detector:
        changed = history.replay(a, p)
        rejected, = [r for r in detector.blocks if r['velocity'] == previous['predicted_departure']]
        req = changed['request']
        if (req['target'] != before['target'] or req['selected_index'] != 0
                or not changed['switch'] or not (changed['contact'] or changed['actual_proof'])
                or any(e['kind'] == 'fixture_contact' for e in changed['events'])):
            raise ValueError('Could not recover a real opportunity from the same request')
        change = dict(source=list(key), original=original, predicted=previous, rejected=rejected,
                      candidates=detector.candidates, checked=detector.checked, blocks=detector.blocks,
                      alternative=changed)
    # Protect the deepest left and right shots from each partner and every
    # observed fixture miss that already had an earlier physical opportunity.
    controls = {tuple(r['source']) for r in rows if r['timing'] == 'after_timed_patch'}
    for group in ('1187', '1189'):
        for sign in (-1, 1):
            wing = [r for r in rows if r['source'][0] == group and r['earned']
                    and r['bounce'][0]*sign > .15]
            controls.add(tuple(min(wing, key=lambda r:r['bounce'][1])['source']))
    checks = []
    for key in sorted(controls):
        pt = points[key]
        context = early.enabled(a) if key[0] == '1189' else nullcontext()
        with context, guard.enabled(a) as detector:
            replay = witness.replay(a, pt, pt['opening_count'])
            checks.append(dict(source=list(key), replay=replay, candidates=detector.candidates,
                               checked=detector.checked, blocked_options=len(detector.blocks)))
    return change, checks


def summarize(rows):
    return dict(deliveries=len(rows), earned=sum(r['earned'] for r in rows),
                distinct_departures=len({r['departure'] for r in rows}),
                touched=sum(r['touch'] for r in rows), clipped=sum(r['clipped'] for r in rows),
                collision_timing=dict(Counter(r['timing'] for r in rows)),
                untouched_with_patch=sum(not r['touch'] and bool(r['actual_patch']) for r in rows))


def run(a):
    start = process_time()
    files, points, probes = inputs()
    ROOT.mkdir(exist_ok=True)
    detector = guard.Guard(a)
    rows = [r for key, pt in points.items() for r in live(detector, key, pt)]
    extra = []
    for r in probes:
        departure, = [e for e in r['events'] if e['kind'] == 'separation' and e['collider'] == 'rival_racket']
        extra.append(dict(id=r['id'], fixtures=[e for e in r['events'] if e['kind'] == 'fixture_contact'],
                          **check_departure(detector, departure)))
    changed, checks = matched(a, points, rows)
    for mod in (switch, early, guard, incoming, history, witness):
        f = Path(mod.__file__).resolve().relative_to(Path.cwd())
        files[str(f)] = _hash(f)
    tape = ROOT/'observations.json.gz'
    _write(tape, dict(files=files, live=rows, historical=extra, matched=changed, protected=checks))
    summary = dict(script=_hash(Path(__file__)), tape=_hash(tape), live=summarize(rows),
                   panels={k:summarize([r for r in rows if r['source'][0] == k]) for k in GROUPS},
                   history=dict(deliveries=len(extra), fixtures=sum(len(x['fixtures']) for x in extra),
                                clipped=sum(r['clipped'] for r in extra)),
                   controls=len(checks), alternative_bounce=changed['alternative']['bounce']['location'],
                   alternative_contact=changed['alternative']['contact'])
    _write(ROOT/'summary.json', summary)
    print(summary, round(process_time()-start, 2), flush=True)


if __name__ == '__main__':
    G = witness.G
    ready = _read(G.S.C.NEAR.source.PLAN)['ready']
    with (G.S.C.speed.fast_court(), witness.W.court(ready) as (court, _), witness.N.course(court),
          G.S.C.NEAR.local.partner.enabled([])):
        run(court)
