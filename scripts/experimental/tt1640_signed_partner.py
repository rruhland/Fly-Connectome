"""Measure realized signed receiving coverage on the five TT1544 rapid panels."""

from collections import Counter
from pathlib import Path

import numpy as np

from . import tt1015_incoming_coverage as flight
from .tt4_transfer_trial import _hash, _read, _write

ARTIFACTS = Path('artifacts')
ROOT = ARTIFACTS / 'tt1640_signed_partner'
PANELS = {
    '1366': 'tt1366_spin_games',
    '1451': 'tt1451_sweep_games',
    '1502': 'tt1502_spinning_transfer',
    '1507': 'tt1507_new_target/target',
    '1543': 'tt1543_late_response',
}
WINGS = {'left': -1, 'right': 1}
WIDE = .40


def wing_paths(path, sign):
    """Clip the piecewise-linear pre-impact path at a signed wing boundary."""
    distance = sign * path[:, 1] - WIDE
    inside = np.flatnonzero(distance >= 0)
    if not len(inside):
        return
    for run in np.split(inside, np.flatnonzero(np.diff(inside) != 1) + 1):
        start, end = run[0], run[-1]
        knots = [path[start:end + 1]]
        for i, j, insert_at in [(start - 1, start, 0), (end + 1, end, 2)]:
            if 0 <= i < len(path) and distance[j] > 0:
                fraction = -distance[i] / (distance[j] - distance[i])
                knot = path[i] + fraction * (path[j] - path[i])
                knot[1] = sign * WIDE
                knots.insert(insert_at, knot[None, :])
        yield np.concatenate(knots)


def target_crossing(path, depth):
    """Interpolate a forward crossing at the requested depth before impact."""
    y = path[:, 2]
    crossings = np.flatnonzero((y[:-1] >= depth) & (y[1:] <= depth) & (y[:-1] > y[1:]))
    if not len(crossings):
        return None
    i = crossings[0]
    fraction = (y[i] - depth) / (y[i] - y[i + 1])
    return (path[i] + fraction * (path[i + 1] - path[i])).tolist()


def wing_evidence(path, cells, stock, wing, sign):
    proof = next((p for p in cells if sign * p['state'][1] >= WIDE), None)
    if proof:
        return dict(proof, atlas='TT273')
    for section in wing_paths(path, sign):
        proof = stock.screen(section, wing)
        if proof:
            return dict(proof, atlas='TT261')
        proof = stock.inner.screen(section)
        if proof:
            return dict(proof, atlas='TT256')
    return None


def verify(path, pins, expected=None):
    digest = _hash(path)
    if expected is not None and digest != expected:
        raise ValueError(f'Changed archived source {path}')
    pins[str(path)] = digest
    return _read(path)


def read_panel(panel, manifest_hashes, pins):
    folder = ARTIFACTS / PANELS[panel]
    manifest = folder / 'prior.json'
    report = verify(manifest, pins, manifest_hashes[str(manifest)])
    entries, misses = [], []
    for i, digest in enumerate(report['files']):
        game = verify(folder / f'prior-{i:02}.json.gz', pins, digest)
        if not game['complete'] or game['index'] != i or game['protocol'] != report['protocol']:
            raise ValueError(f'Incomplete or mismatched game {panel}:{i}')
        for j, point in enumerate(game['points']):
            placements = point['placements']
            for entry in flight.incoming(point):
                leg = entry['leg']
                if leg:
                    previous = placements['delivered'][leg - 1]['near_contact']['ball']
                    entries.append((entry, i, j, placements['requested'][leg], placements['delivered'][leg], previous))
            awards = sum(r['legal'] for r in point['credit'])
            later = max(0, len(placements['delivered']) - 1)
            if awards != later:
                if awards != later + 1 or not placements['delivered'][-1]['near_landed']:
                    raise ValueError('Unaccounted awarded shot')
                req = placements['requested'][later + 1]
                misses.append(dict(game=i, point=j, launch=point['card']['id'], leg=req['leg'],
                                   target=req['target'], reason=point['events'][-1]['reason']))
    coverage = report['coverage']
    if (len(entries), len(entries) + len(misses)) != (coverage['answered'], coverage['legal']):
        raise ValueError(f'Archived answer count disagrees for {panel}')
    return entries, misses, len(report['files'])


def measure(panel, entries, atlas, stock):
    keys = list(atlas.all)
    bounds = np.asarray([flight.patches.cell_bounds(k) for k in keys])
    for source, (path, error, velocity_error) in zip(entries, flight.paths([e[0] for e in entries]), strict=True):
        entry, game, point, req, offer, previous = source
        xyz = path[:, 1:4]
        mask = np.all((bounds[:, 0] <= xyz.max(axis=0)) & (bounds[:, 1] >= xyz.min(axis=0)), axis=1)
        cells = [p for i in np.flatnonzero(mask) if (p := atlas.screen(path, keys[i]))]
        timed = {wing: wing_evidence(path, cells, stock, wing, sign) for wing, sign in WINGS.items()}
        preview = req.get('preview', {})
        yield dict(panel=panel, game=game, point=point, launch=entry['launch'], leg=entry['leg'],
                   paid=entry['paid'], touch=entry['touch'], previous_touch=previous, target=req['target'],
                   requested_brush=req.get('brush'), planned_brush=preview.get('brush'),
                   selected=req.get('selected_sector'), forecast=preview.get('reach_certificate'),
                   forecast_at_aim=preview.get('expected_receive'),
                   at_aim=target_crossing(path, req['target'][1]), line=offer['receive_line'],
                   bounce=offer['near_bounce']['ball'], post_bounce_velocity=entry['start']['velocity'],
                   timed_wings=timed, cells=cells, error_m=error, velocity_error_mps=velocity_error)


def quant(values):
    return np.round(np.percentile(values, [10, 50, 90]), 5).tolist() if len(values) else []


def touches(row, sign):
    return bool(row['touch'] and sign * row['touch'][0] >= WIDE)


def wing_summary(rows, wing, sign):
    timed = [r for r in rows if r['timed_wings'][wing]]
    actual = [r for r in rows if touches(r, sign)]
    available = [r for r in rows if r['timed_wings'][wing] or touches(r, sign)]
    at_aim = [r for r in rows if r['at_aim']]
    forecast = [r for r in rows if r['forecast']]
    return dict(
        deliveries=len(rows), timed=len(timed), touches=len(actual), available=len(available),
        legal_contacts=sum(r['paid'] for r in actual), legal_after_opportunity=sum(r['paid'] for r in available),
        timed_sources=dict(Counter(r['timed_wings'][wing]['atlas'] for r in timed)),
        timed_programs=dict(Counter(str(r['timed_wings'][wing].get('program')) for r in timed)),
        after_opposite_contact=sum(sign * r['previous_touch'][0] <= -.12 for r in available),
        forecast_n=len(forecast), forecast_in_wing=sum(sign * r['forecast']['state'][1] >= WIDE for r in forecast),
        aim_n=len(at_aim), aim_x_m=quant([r['at_aim'][1] for r in at_aim]),
        aim_outward_error_m=quant([sign * (r['at_aim'][1] - r['target'][0]) for r in at_aim]),
        contact_x_m=quant([r['touch'][0] for r in actual]),
        contact_height_m=quant([r['touch'][2] for r in actual]),
        contact_depth_m=quant([-r['touch'][1] for r in actual]),
        line_pace_mps=quant([-r['line']['velocity'][1] for r in available if r['line']]))


def spatial(rows, atlas):
    """TT273's physical stock-route cells, with at least two programs per cell."""
    by_row = [{tuple(p['cell']) for p in r['cells']} for r in rows]
    actual = [{flight.patches.cell(r['touch'])} if r['touch'] else set() for r in rows]
    result = {}
    for size in (2, 3):
        support = {k[:size] for k in atlas.all}
        timed = [{k[:size] for k in group} & support for group in by_row]
        touched = [{k[:size] for k in group} & support for group in actual]
        combined = [a | b for a, b in zip(timed, touched, strict=True)]
        regions = {'all': support, 'left': {k for k in support if k[0] <= -5},
                   'right': {k for k in support if k[0] >= 4},
                   'left_inner_wing': {k for k in support if k[0] == -4},
                   'right_inner_wing': {k for k in support if k[0] == 3}}
        for label, region in regions.items():
            seen = set().union(*combined) & region
            result[f'{size}d_{label}'] = dict(
                supported=len(region), timed=len(set().union(*timed) & region),
                touched=len(set().union(*touched) & region), union=len(seen),
                one_cell_per_ball=flight.match(combined, region),
                missing=[list(k) for k in sorted(region - seen)])
    return result


def atlas_wings(stock):
    output = {}
    for wing, sign in WINGS.items():
        rows, centers, *_ = stock.sectors[wing]
        wide = [r for r, x in zip(rows, centers[:, 0], strict=True) if sign * x >= WIDE]
        output[wing] = dict(centers=len(rows), programs=len({r['program'] for r in rows}),
                            wide_centers=len(wide), wide_programs=len({r['program'] for r in wide}),
                            x_minmax_m=[float(min(centers[:, 0])), float(max(centers[:, 0]))])
    return output


def defense_context(pins):
    fixed = verify(ARTIFACTS / 'tt1543_late_response/fixed.json', pins)['coverage']
    data = verify(ARTIFACTS / 'tt1545_deep_defense/receipt.json.gz', pins)
    row = data['row']
    report = row['after']['placements']['requested'][-1]['defense']
    rescue = report['rescue']
    table = next(e for e in reversed(row['after']['events']) if e['kind'] == 'separation' and e.get('collider') == 'table')
    probe = verify(ARTIFACTS / 'tt1521_replies/replay.json.gz', pins)
    recoveries = []
    for case in probe['rows']:
        before, after = case['before'], case['after']['stats']
        if after['answered'] > before['answered']:
            recoveries.append(dict(launch=case['launch'], before=before['answered'], after=after['answered'],
                                   awards=before['near']))
    return dict(fixed_panel_replies=fixed['answered'], fixed_panel_awards=fixed['legal'],
                launch=row['launch'], before=row['before']['answered'], after=row['after']['stats']['answered'],
                awards=row['before']['near'], exact_events_and_placements=row['exact'],
                reason=row['before']['reason'], last_table_separation=table['ball'],
                native_legal_forecast_bounces=[r['native_legal_outward_bounce'] for r in (report, rescue)],
                timed_receiving_patches=[r.get('certified_reachable', 0) for r in (report, rescue)],
                selected_recoveries=recoveries)


def run():
    pins = {str(Path(__file__).resolve().relative_to(Path.cwd())): _hash(Path(__file__))}
    modules = (flight, flight.court, flight.physics, flight.patches, flight.patches.stock)
    for module in modules:
        path = Path(module.__file__).resolve().relative_to(Path.cwd())
        pins[str(path)] = _hash(path)
    stock = flight.patches.stock
    for path in (stock.INNER, stock.ROUTES, stock.ROUTE_INDEX, *flight.patches.OFFER_SOURCES):
        pins[str(path)] = _hash(path)
    baseline = verify(ARTIFACTS / 'tt1544_bounce_pressure/summary.json', pins)
    atlas, stock = flight.patches.atlas(), stock.atlas()
    panels, rows, failures = {}, [], []
    for panel in PANELS:
        entries, misses, games = read_panel(panel, baseline['files'], pins)
        new = list(measure(panel, entries, atlas, stock))
        if [sum(r['paid'] for r in new), len(new)] != baseline['panels'][panel]['earned']:
            raise ValueError(f'TT1544 receipt accounting changed for {panel}')
        panels[panel] = dict(games=games, physical_replies=len(new), awards=len(new) + len(misses),
                             wings={k: wing_summary(new, k, s) for k, s in WINGS.items()})
        rows.extend(new)
        failures.extend(dict(r, panel=panel) for r in misses)
    result = {}
    for wing, sign in WINGS.items():
        requests = [r for r in rows if sign * r['target'][0] >= WIDE]
        result[wing] = dict(
            all=wing_summary(rows, wing, sign), requested=wing_summary(requests, wing, sign),
            brushed=wing_summary([r for r in requests if r['planned_brush']], wing, sign),
            other=wing_summary([r for r in requests if not r['planned_brush']], wing, sign))
    ROOT.mkdir(exist_ok=True)
    receipts = ROOT / 'receipts.json.gz'
    _write(receipts, rows)
    report = dict(pins=pins, receipts=_hash(receipts), physical_replies=len(rows),
                  awards=len(rows) + len(failures), failures=failures, panels=panels, wings=result,
                  tt261_support=atlas_wings(stock), spatial=spatial(rows, atlas), defense=defense_context(pins),
                  max_endpoint_error_m=max(r['error_m'] for r in rows),
                  starts=len({(r['panel'], r['game']) for r in rows}),
                  distinct_launches=len({r['launch'] for r in rows}))
    _write(ROOT / 'summary.json', report)
    print(report['physical_replies'], report['awards'], report['failures'])
    for wing, group in report['wings'].items():
        print(wing, {k: [v[f] for f in ('deliveries', 'timed', 'touches', 'available', 'legal_contacts')]
                     for k, v in group.items()})
    print({k: {key: val for key, val in v.items() if key != 'missing'} for k, v in report['spatial'].items()})


if __name__ == '__main__':
    run()
