"""Audit TT1286 before actual impact, independently of the TT1015 fallback order."""
from copy import copy
from pathlib import Path

import numpy as np

from . import tt1287_court_audit as audit
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1288_patch_audit')
census = audit.census
flight = census.flight
stock = flight.patches.stock
SECTORS = census.SECTORS


def all_patches(path):
    """Apply the original timed screens, with no suppression by contact or other atlas."""
    cells = flight.patches.atlas()
    for best in cells.scan(path):
        key = tuple(best['cell'])
        for i in range(len(cells.all[key][0])):
            proof = cells.screen(path, key, only=i)
            if proof:
                yield dict(proof, atlas='TT273')
    atlas = stock.atlas()
    for sector, (records, *_) in atlas.sectors.items():
        best = atlas.screen(path, sector)
        if best:
            for i in range(len(records)):
                proof = atlas.screen(path, sector, witness_index=i)
                if proof:
                    yield dict(proof, atlas='TT261', sector=sector)
    # TT256 returns just its best witness. Reuse its exact evaluator on
    # individual nearby records without changing any timing or area limits.
    inner = atlas.inner
    best = inner.screen(path)
    if best:
        single = copy(inner)
        xyz = path[:, 1:4]
        near = ((inner.center >= xyz.min(axis=0)-.080) &
                (inner.center <= xyz.max(axis=0)+.080))
        found = 0
        for i in np.flatnonzero(np.all(near, axis=1)):
            for key in ('rows', 'center', 'normal', 'clock', 'plane', 'earned', 'clearance'):
                setattr(single, key, getattr(inner, key)[i:i+1])
            proof = single.screen(path)
            if proof:
                found += 1
                yield dict(proof, atlas='TT256', support_index=int(i))
        if found != best['candidate_count']:
            raise ValueError('Inconsistent TT256 proof count')


def identity(proof):
    atlas = proof.get('atlas', 'TT256')
    if atlas == 'TT273':
        return atlas, tuple(proof['cell']), proof['witness_index']
    return atlas, proof.get('sector'), proof['support_index']


def regions(positions):
    return [s for s, inside in SECTORS.items() if any(inside(*p) for p in positions)]


def classify(proofs):
    return regions([p['state'][1:4] for p in proofs])


def measure(entry, recorded, path, point):
    leg = entry['leg']
    placement = point['placements']
    req = placement['requested'][leg]
    d = placement['delivered'][leg]
    family = audit.pilot.S.family(point['card'], leg)
    if family == 'original':
        family = audit.pilot.S.low.wings.kind(req['target'])
    preview = req['preview']
    forecast = preview['reach_certificate']
    predicted = np.asarray(forecast['state'][:7])
    stop = entry['stop']['time'] - entry['leave']
    delta = {}
    if path[0, 0] <= predicted[0] <= path[-1, 0]:
        at = np.array([np.interp(predicted[0], path[:, 0], col) for col in path.T])
        delta = dict(at_preview_time=at.tolist(),
            position_error_m=float(np.linalg.norm(at[1:4]-predicted[1:4])),
            velocity_error_mps=float(np.linalg.norm(at[4:7]-predicted[4:7])))
    actual = list(all_patches(path))
    match = next((p for p in actual if identity(p) == identity(forecast)), None)
    if match:
        delta.update(crossing_s=match['state'][0],
                     crossing_error_s=match['state'][0]-predicted[0])
    old = recorded['proofs'] + ([recorded['extra_support']] if recorded['extra_support'] else [])
    touch = regions([entry['touch']]) if entry['touch'] else []
    census_sectors = sorted(set(touch + classify(old)))
    expanded = sorted(set(touch + classify(actual)))
    if not set(census_sectors).issubset(expanded):
        raise ValueError('An earlier sector disappeared from the full scan')
    return dict(start=entry['game'], point=entry['point'], launch=entry['launch'], leg=leg,
        family=family, goal=req['target'], paid=entry['paid'], touch=entry['touch'],
        stop_s=stop, last_sample_s=float(path[-1, 0]),
        predicted=forecast, extreme=preview.get('extreme', False), matched=bool(match),
        stop_after_preview_s=float(stop-predicted[0]),
        bounce_error_m=float(np.linalg.norm(np.array(d['near_bounce']['location'])-forecast['predicted_bounce'])),
        primary_proofs=old, all_proofs=actual, timed=classify(actual), contacts=touch,
        census=census_sectors, expanded=expanded, **delta)


def summary(rows):
    groups = {}
    for family, key in [('low', 'low_95'), ('deep', 'deep'), ('left', 'outer_left'),
                        ('right', 'outer_right'), ('high', 'high_125')]:
        requests = [r for r in rows if r['family'] == family]
        expected = [r for r in requests if r['extreme']]
        groups[family] = dict(delivered=len(requests), preview=len(expected),
            preview_witness_found=sum(r['matched'] for r in expected),
            stop_before_preview=sum(r['stop_after_preview_s'] < 0 for r in expected),
            timed=sum(key in r['timed'] for r in requests),
            census=sum(key in r['census'] for r in requests),
            expanded=sum(key in r['expanded'] for r in requests),
            touched_in_sector=sum(key in r['contacts'] for r in requests),
            legal_at_any_position=sum(r['paid'] for r in requests))
    by_sector = {}
    for key in SECTORS:
        by_sector[key] = {k:sum(key in r[k] for r in rows)
                          for k in ('census', 'timed', 'contacts', 'expanded')}
        by_sector[key].update(
            legal_contacts=sum(r['paid'] and key in r['contacts'] for r in rows),
            legal_after_opportunity=sum(r['paid'] and key in r['expanded'] for r in rows))
    return dict(delivered=len(rows), contacts=sum(bool(r['touch']) for r in rows),
                paid=sum(r['paid'] for r in rows), by_family=groups, by_sector=by_sector)


def run():
    ROOT.mkdir(exist_ok=True)
    pins = {}
    for module in (audit, audit.pilot.S, census, flight, flight.patches, stock, audit.pilot.S.low.switch.reach):
        path = Path(module.__file__).resolve().relative_to(Path.cwd())
        pins[str(path)] = _hash(path)
    for path in (stock.INNER, stock.ROUTES, stock.ROUTE_INDEX, audit.ROOT/'summary.json'):
        pins[str(path)] = _hash(path)
    original = _read(audit.ROOT/'summary.json')
    pins[audit.ROOT.as_posix()+'/replies.json.gz'] = original['receipts']
    receipts = census.verified(audit.ROOT/'replies.json.gz', original['receipts'])
    expected = {(r['start'], r['point'], r['leg']):r for r in receipts}
    base = audit.pilot.ROOT
    rows, unearned = [], []
    plan = base/'protocol.json'
    report = base/'prior.json'
    for f in (plan, report):
        pins[str(f)] = original['pins'][str(f)]
        census.verified(f, pins[str(f)])
    for i, digest in enumerate(_read(report)['files']):
        source = base/f'prior-{i:02}.json.gz'
        if original['pins'][str(source)] != digest:
            raise ValueError('Unmatched tape manifest')
        pins[str(source)] = digest
        game = census.verified(source, digest)
        audit.pilot.S.check_game(game)
        inputs, _, blocked = census.record_game(game, i)
        if blocked:
            raise ValueError('Unexpected obstruction in TT1286')
        for entry, (path, dx, dv) in zip(inputs, flight.paths(inputs), strict=True):
            j, leg = entry['point'], entry['leg']
            old = expected.pop((i, j, leg))
            if (entry['launch'], entry['paid'], entry['touch']) != (old['launch'], old['paid'], old['touch']):
                raise ValueError('Changed original receipt')
            row = measure(entry, old, path, game['points'][j])
            rows.append(dict(row, endpoint_error_m=dx, endpoint_error_mps=dv))
        for j, point in enumerate(game['points']):
            count = len(point['placements']['delivered'])
            for req in point['placements']['requested'][count:]:
                if not req['leg']:
                    continue
                if req['selected_sector'] or point['placements']['delivered'][-1]['near_landed']:
                    raise ValueError('Unaccounted earned request')
                unearned.append(dict(start=i, point=j, launch=point['card']['id'], leg=req['leg'],
                    family=audit.pilot.S.family(point['card'], req['leg']), reason=point['events'][-1]['reason']))
    if expected or len(rows) != len(receipts):
        raise ValueError('Missing TT1287 receipts')
    stats = summary(rows)
    for k, sector in original['panel']['sectors'].items():
        if sector['offers'] != stats['by_sector'][k]['census']:
            raise ValueError('Changed published count')
    tape = ROOT/'witnesses.json.gz'
    _write(tape, dict(rows=rows, unearned=unearned, pins=pins))
    _write(ROOT/'summary.json', dict(script=_hash(Path(__file__)), witnesses=_hash(tape), **stats))
    print(stats)


if __name__ == '__main__':
    run()
