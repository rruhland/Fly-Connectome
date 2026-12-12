"""Compare realized switching replies with stock SO101 contact and flight evidence."""
from collections import Counter
from itertools import islice
from pathlib import Path

from . import tt1015_incoming_coverage as flight
from . import tt1185_switch_audit as change
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1235_switch_coverage')
PANELS = {
    'scheduled': ('tt1186_rapid_control', 'prior'),
    'switch': ('tt1187_switch_games', 'prior'),
    'earlier': ('tt1189_early_games', 'prior'),
    'fresh_prior': ('tt1203_fresh_switch', 'prior'),
    'fresh_added': ('tt1203_fresh_switch', 'added'),
}
REFERENCE = ('practice', 'prior', 'low')
HISTORY = (957, 969, 994)
SECTORS = {
    'high_125': lambda x, y, z: z >= 1.25,
    'high_120': lambda x, y, z: z >= 1.20,
    'outer_left': lambda x, y, z: x <= -.40,
    'outer_right': lambda x, y, z: x >= .40,
    'low_95': lambda x, y, z: z < .95,
    'forward': lambda x, y, z: y >= -1.20,
    'deep': lambda x, y, z: y < -1.60,
}


def verified(path, digest):
    if _hash(path) != digest:
        raise ValueError(f'Historical input changed: {path}')
    return _read(path)


def clamp_block(point, offer):
    """A terminal clamp hit at or before bounce leaves no post-bounce offer."""
    if offer['near_contact'] or offer['near_landed']:
        return None
    terminal = next(event for event in point['events'] if event['kind'] == 'point')
    if terminal['reason'] != 'fixture_contact' or terminal['time'] > offer['near_bounce']['time']:
        return None
    return next((event for event in point['events'] if event['kind'] == 'fixture_contact'
                 and event['time'] == terminal['time']
                 and event['time'] >= offer['far_contact']['time']
                 and event['collider'].startswith('tt29_clamp_')), None)


def record_game(game, slot):
    physics, recorded, blocked = [], [], []
    for point_index, point in enumerate(game['points']):
        offers = point['placements']['delivered']
        eligible = len(offers)
        if offers and (block := clamp_block(point, offers[-1])):
            eligible -= 1
            blocked.append(dict(start=slot, point=point_index, leg=offers[-1]['leg'],
                                launch=point['card']['id'], collider=block['collider'],
                                ball=block['ball']))
        clips = islice(flight.incoming(point), eligible)
        values = islice(change.offers(point), eligible)
        for path, row in zip(clips, values, strict=True):
            if path['leg'] != row['i'] or path['paid'] != row['paid']:
                raise ValueError('Flight evidence and transition disagree')
            if row['i']:
                physics.append(dict(path, game=slot, point=point_index))
                recorded.append(dict(row, start=slot, point=point_index))
    return physics, recorded, blocked


def collect(folder, role, pins):
    summary_path = folder/f'{role}.json'
    plan_path = folder/'protocol.json'
    source = _read(summary_path)
    protocol = _hash(plan_path)
    if source['protocol'] != protocol or len(source['files']) != 12:
        raise ValueError('Invalid game manifest')
    pins.update({str(summary_path): _hash(summary_path), str(plan_path): protocol})
    rows, transitions, blocked = [], [], []
    returns = 0
    for slot, digest in enumerate(source['files']):
        path = folder/f'{role}-{slot:02}.json.gz'
        game = verified(path, digest)
        pins[str(path)] = digest
        if game['protocol'] != protocol or game['index'] != slot or not game['complete']:
            raise ValueError('Incomplete or unexpected game')
        paths, records, obstructions = record_game(game, slot)
        rows.extend(flight.witnesses(paths))
        transitions.extend(records)
        blocked.extend(obstructions)
        returns += game['returns']
    if len(rows) + len(blocked) != source['coverage']['answered']:
        raise ValueError('Missing recorded partner delivery')
    receipts = [dict(row, **transition) for row, transition in zip(rows, transitions, strict=True)]
    return receipts, dict(legal_arm_returns=returns, playable_replies=len(rows), blocked=blocked)


def observed(row, bins):
    """Use actual contacts and timed TT273 proofs for cell comparisons."""
    touched = None if row['touch'] is None else flight.patches.cell(row['touch'])[:bins]
    possible = {tuple(proof['cell'][:bins]) for proof in row['proofs']}
    if touched is not None:
        possible.add(touched)
    return touched, possible


def spatial(rows, support, bins, reference=()):
    observed_rows = [observed(row, bins) for row in rows]
    possible = set().union(*(keys for _, keys in observed_rows))
    touched = {cell for cell, _ in observed_rows if cell is not None}
    paid = {cell for row, (cell, _) in zip(rows, observed_rows, strict=True)
            if row['paid'] and cell is not None}
    return dict(supported=len(support), touched=len(touched & support), paid=len(paid & support),
                available=len(possible & support), distinct_max=flight.match(
                    [keys for _, keys in observed_rows], support),
                cells=[list(c) for c in sorted(possible & support)],
                missing_calibration=[list(c) for c in sorted(support - possible)],
                missing_reference_paid=[list(c) for c in sorted(set(reference) - possible)])


def grade(rows):
    return dict(offers=len(rows), legal=sum(row['paid'] for row in rows),
                touches=sum(bool(row['touch']) for row in rows),
                starts=len({row['launch'] for row in rows}),
                no_reach_evidence=sum(not (row['touch'] or row['proofs'] or row['extra_support'])
                                      for row in rows))


def sector_report(rows):
    result = {}
    for key, covers in SECTORS.items():
        in_sector = []
        actual = []
        for row in rows:
            touch = row['touch'] and covers(*row['touch'])
            proofs = row['proofs'] + ([row['extra_support']] if row['extra_support'] else [])
            if touch:
                actual.append(row)
            if touch or any(covers(*proof['state'][1:4]) for proof in proofs):
                in_sector.append(row)
        result[key] = dict(**grade(in_sector), touches_in_sector=len(actual),
                           legal_touches_in_sector=sum(row['paid'] for row in actual))
    return result


def transitions(rows):
    known = [r for r in rows if r['v']]
    pace = {'slow': lambda pace: pace < 3.10, 'fast': lambda pace: pace >= 3.90}
    wing = {'left': lambda x: x <= -.25, 'right': lambda x: x >= .25,
            'center': lambda x: abs(x) < .25}
    cross = [r for r in known if r.get('cross')]
    return dict(unknown=grade([r for r in rows if r['n'] is None]),
        crossing=grade(cross), multiple=grade([r for r in known if (r['n'] or 0) >= 2]),
        non_crossing=grade([r for r in known if r.get('cross') is False]),
        crossing_by_pace={k: grade([r for r in cross if speed(r['v']['pace'])])
                          for k, speed in pace.items()},
        lane_by_pace={k: {lane: grade([r for r in known if speed(r['v']['pace']) and side(r['v']['x'])])
                          for lane, side in wing.items()} for k, speed in pace.items()},
        rapid_interval=grade([r for r in rows if r['dt'] < 1.50]),
        far_strike_intervals_s=change.quant([r['dt'] for r in rows]),
        bounce_to_contact_s=change.quant([r['after_bounce'] for r in rows]))


def supported_cells():
    grid = flight.grid
    calibration = grid.analyze(grid.calibration(), [], grid.GRIDS[0])
    return {2: {(r['ix'], r['iz']) for r in calibration['cells']},
            3: set(flight.patches.atlas().all)}


def summarize(rows, support, reference):
    return dict(overall=grade(rows), sectors=sector_report(rows),
                spatial={f'{n}d': spatial(rows, cells, n, reference[n])
                         for n, cells in support.items()})


def run():
    pins = {str(Path(__file__).relative_to(Path.cwd())): _hash(Path(__file__))}
    source_path = flight.ROOT/'summary.json'
    source = _read(source_path)
    ledger_path = flight.ROOT/'witnesses.json.gz'
    ledger = verified(ledger_path, source['ledger_sha256'])
    pins.update({str(source_path): _hash(source_path), str(ledger_path): source['ledger_sha256']})
    for path in (flight.grid.POSES, flight.grid.ROUTES, flight.patches.stock.ROUTE_INDEX):
        if _hash(path) != source['pins'][str(path)]:
            raise ValueError(f'Changed attained calibration: {path}')
        pins[str(path)] = source['pins'][str(path)]

    change_path = change.ROOT/'summary.json'
    historical_change = _read(change_path)['cohorts']
    pins[str(change_path)] = _hash(change_path)
    historical = {}
    for label in HISTORY:
        path = change.ROOT/f'{label}.json.gz'
        digest = historical_change[str(label)]['rows']
        historical[str(label)] = change.matched(verified(path, digest))
        pins[str(path)] = digest

    support = supported_cells()
    reference_rows = [r for name in REFERENCE for r in ledger[name] if r['leg']]
    reference = {n: {flight.patches.cell(r['touch'])[:n] for r in reference_rows if r['paid']} & cells
                 for n, cells in support.items()}
    evidence = {}
    report = dict(historical_change=historical, historical_wider=summarize(reference_rows, support, reference))
    cohorts = report['cohorts'] = {}
    for panel, (name, role) in PANELS.items():
        rows, deliveries = collect(ROOT.parent/name, role, pins)
        evidence[panel] = rows
        cohorts[panel] = dict(deliveries=deliveries, **summarize(rows, support, reference),
                              transitions=transitions(rows), matched=change.matched(rows))
    for name, groups in (('incumbent_switch', ('switch', 'fresh_prior')),
                         ('all_switch', ('switch', 'earlier', 'fresh_prior', 'fresh_added'))):
        rows = [r for panel in groups for r in evidence[panel]]
        cohorts[name] = dict(**summarize(rows, support, reference), transitions=transitions(rows))

    ROOT.mkdir(exist_ok=True)
    receipts = ROOT/'replies.json.gz'
    _write(receipts, evidence)
    _write(ROOT/'summary.json', dict(pins=pins, receipts_sha256=_hash(receipts), **report))


if __name__ == '__main__':
    run()
