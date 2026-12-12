"""Compare live TT1760 games with their full original physical rosters."""

from collections import Counter
from math import ceil
from pathlib import Path
import sys

from . import tt1185_switch_audit as line, tt1405_mixed_budget as onset
from . import tt1544_bounce_pressure as bounce, tt1640_signed_partner as reach
from . import tt1760_live_left as live
from .tt4_transfer_trial import _hash, _read, _write


def read_games(folder):
    protocol = folder / 'protocol.json'
    p = _read(protocol)
    manifest = _read(folder / 'prior.json')
    replay = _read(folder / 'replay/prior.json')
    if manifest['protocol'] != _hash(protocol) or replay['checker'] != _hash(Path(live.W.W.__file__)):
        raise ValueError('Live run used a different protocol')
    records = iter(replay['points'])
    games = []
    previous = p['start']
    for i, digest in zip(p['indices'], manifest['files'], strict=True):
        f = folder / f'prior-{i:02}.json.gz'
        if _hash(f) != digest:
            raise ValueError('Changed game archive')
        game = _read(f)
        if game['index'] != i or not game['complete'] or game['start'] != previous:
            raise ValueError('Incomplete enrollment or carried memory')
        previous = game['end']
        for pt in game['points']:
            witness = next(records)
            if witness['source'] != digest or witness['steps'] != len(pt['actions']):
                raise ValueError('Unmatched native signed replay')
        games.append(game)
    if next(records, None) is not None:
        raise ValueError('Unmatched replay entries')
    return games, dict(stats=manifest['stats'], coverage=manifest['coverage'],
                       signed_controls=replay['commands'], native_contacts=replay['contacts'],
                       replay_sha256=_hash(folder / 'replay/prior.json'))


def earned_requests(games):
    for i, game in enumerate(games):
        for j, pt in enumerate(game['points']):
            placements = pt['placements']
            for leg in range(1, sum(c['legal'] for c in pt['credit']) + 1):
                delivered = placements['delivered'][leg] if leg < len(placements['delivered']) else None
                req = placements['requested'][leg] if leg < len(placements['requested']) else {}
                yield i, j, leg, pt, req, delivered


def signed_rows(panel, games):
    entries = []
    for i, game in enumerate(games):
        for j, pt in enumerate(game['points']):
            places = pt['placements']
            for item in reach.flight.incoming(pt):
                leg = item['leg']
                if not leg:
                    continue
                prior = places['delivered'][leg - 1]['near_contact']['ball']
                entries.append((item, i, j, places['requested'][leg], places['delivered'][leg], prior))
    cells = reach.flight.patches.atlas()
    return list(reach.measure(panel, entries, cells, reach.flight.patches.stock.atlas()))


def summarize(games, source, rows):
    points = [pt for game in games for pt in game['points']]
    actual = [r for pt in points for r in bounce.offers(pt)]
    optical = [r for i, game in enumerate(games) for pt in game['points']
               for r in onset.point_rows(pt, i, '1760') if r['leg']]
    selections, searches = [], Counter()
    for i, j, leg, pt, req, reply in earned_requests(games):
        place = req.get('target')
        side = 'none' if place is None else 'left' if place[0] <= -.40 else 'right' if place[0] >= .40 else 'other'
        searches[f'{side}_earned'] += 1
        searches[f'{side}_delivered'] += bool(reply)
        if not reply:
            selections.append(dict(index=i, point=j, leg=leg, launch=pt['card']['id'], mode='unanswered',
                                   target=place, reason=pt['events'][-1]['reason']))
        if side != 'left' or 'left_search' not in req:
            continue
        attempts = req['left_search']
        used = (req.get('preview') or {}).get('fast_left_mode')
        searched = any(a['guide'] or a['depth'] for a in attempts)
        searches['searched'] += searched
        searches['search_fallback'] += searched and not used
        searches['left_ineligible'] += not searched
        if used:
            selections.append(dict(index=i, point=j, leg=leg, launch=pt['card']['id'], mode=used, target=place,
                                   physical_reply=bool(reply)))
    awards = source['stats']['total']
    answered = source['coverage']['answered']
    if not (answered == len(rows) == len(actual) and awards == sum(n for k, n in searches.items() if k.endswith('_earned'))):
        raise ValueError('Physical reply denominator disagrees with independent records')
    return dict(stats=source['stats'], answers=[answered, awards],
                signed_controls=source['signed_controls'], native_contacts=source['native_contacts'],
                replay_sha256=source['replay_sha256'],
                bounce=bounce.stats(actual), line=line.summarize(line.records(games)),
                signed={wing: reach.wing_summary(rows, wing, sign) for wing, sign in reach.WINGS.items()},
                optical_wings={k: onset.count([r for r in optical if r['family'] == k]) for k in ('left', 'right', 'other')},
                searches=dict(searches), selections=selections,
                spatial=reach.spatial(rows, reach.flight.patches.atlas()))


def matches(plain, changed, case):
    i, j, leg = (case[k] for k in ('index', 'point', 'leg'))
    if j >= len(plain[i]['points']):
        return False
    a, b = (games[i]['points'][j] for games in (plain, changed))
    if a['shot'] != b['shot'] or leg >= len(a['placements']['requested']) or leg > len(a['counted_times']):
        return False
    release = b['counted_times'][leg - 1]
    stop = ceil(release * 60. - 1e-8)
    if a['counted_times'][leg - 1] != release or a['actions'][:stop] != b['actions'][:stop]:
        return False
    request_a, request_b = (p['placements']['requested'][leg] for p in (a, b))
    keys = ('target', 'time_s', 'carriage', 'observed_ball', 'observed_incoming', 'observed_spin')
    return (all(request_a[k] == request_b[k] for k in keys)
            and [e for e in a['events'] if e['time'] <= release] == [e for e in b['events'] if e['time'] <= release])


def response(games, case):
    i, j, leg = (case[k] for k in ('index', 'point', 'leg'))
    pt = games[i]['points'][j]
    fixed = list(line.offers(pt))
    all_bounce = list(bounce.offers(pt))
    if leg >= len(fixed):
        return None
    r, b = fixed[leg], all_bounce[leg - 1]
    return dict(paid=r['paid'], touch=r['touched'], line=r['v'], interval=r['dt'],
                line_multiple=(r['n'] or 0) >= 2, bounce_multiple=b['multiple'],
                bounce_values=b['v'], spin_change=b['spin_change'])


def report(panel):
    folder = live.ROOT / panel
    live.verify_plan(panel)
    base, source = read_games(live.BASES[panel])
    trial, current = read_games(folder)
    for old, new in zip(base, trial, strict=True):
        if live.L.H.H.base.opening(old) != live.L.H.H.base.opening(new):
            raise ValueError('Opening changed between matched physical games')
    old_rows, new_rows = (signed_rows(panel, g) for g in (base, trial))
    results = dict(ordinary=summarize(base, source, old_rows), targeted=summarize(trial, current, new_rows))
    spatial = {(r['game'], r['point'], r['leg']):r for r in new_rows}
    visits = []
    for r in results['targeted']['selections']:
        if r['mode'] == 'unanswered':
            continue
        changed = response(trial, r)
        matched = matches(base, trial, r)
        original = response(base, r) if matched else None
        physical = spatial.get((r['index'], r['point'], r['leg']))
        wing = bool(physical and (physical['timed_wings']['left'] or reach.touches(physical, -1)))
        actual = bool(changed and changed['line_multiple'] and changed['bounce_multiple'] and wing)
        pace = None
        cadence = None
        if original and changed and original['line'] and changed['line']:
            pace = changed['line']['pace'] - original['line']['pace']
            cadence = changed['interval'] - original['interval']
        visits.append(dict(r, matched=matched, same_start_memory=base[r['index']]['start'] == trial[r['index']]['start'],
                           joint=actual, physical_wing=wing, ordinary=original, targeted=changed,
                           pace_change=pace, interval_change=cadence,
                           meets_matched_gate=bool(actual and pace is not None and pace >= -.02 and cadence <= .08)))
    differences = [i for i, (a, b) in enumerate(zip(base, trial, strict=True))
                   if [p['events'] for p in a['points']] != [p['events'] for p in b['points']]]
    commands = [i for i, (a, b) in enumerate(zip(base, trial, strict=True))
                if [p['actions'] for p in a['points']] != [p['actions'] for p in b['points']]]
    receipt = folder / 'signed.json.gz'
    _write(receipt, dict(ordinary=old_rows, targeted=new_rows))
    summary = dict(protocol=_hash(folder / 'protocol.json'), replay_rows=_hash(receipt),
                   actual_different_games=differences, different_control_games=commands,
                   results=results, visits=visits)
    _write(folder / 'summary.json', summary)
    for kind, data in results.items():
        print(panel, kind, data['stats'], data['answers'], data['searches'], data['bounce']['multi'],
              data['bounce']['repeated'], {k: v['available'] for k, v in data['signed'].items()}, flush=True)
    print('selected', visits, flush=True)


if __name__ == '__main__':
    report(sys.argv[1])
