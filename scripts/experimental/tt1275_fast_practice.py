"""Audit distinct examples of rapid, deep returns in earlier physical practice."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from . import tt1155_practice_archive as archive


ROOT = Path('artifacts/tt1275_fast_practice')
ARTIFACTS = ROOT.parent
PANELS = (1189, 1251)
GRAVITY = 9.81
TABLE_HEIGHT = .78
SPEED = 4.
DEPTH = .75
HEIGHT = 1.


def folder(study):
    path, = ARTIFACTS.glob(f'tt{study}_*')
    return path


def read(path, pins, expected=None):
    digest = archive.digest(path)
    if expected is not None and digest != expected:
        raise ValueError(f'Changed historical receipt {path}')
    pins[str(path)] = digest
    return archive.load(path)


@lru_cache(maxsize=8)
def point(source, index):
    record = archive.load(Path(source))
    return (record['points'] if 'points' in record else [record['point']])[index]


def identity(row):
    return row['launch'], row['fingerprint']


def disjoint(a, b):
    return a['launch'] != b['launch'] and a['fingerprint'] != b['fingerprint']


def body(current, previous):
    q = np.asarray(current['q'][:5])
    return np.r_[q, q - previous['q'][:5], np.asarray(current['ref'][:5]) - q]


def projected_depth(x):
    """Gravity-only depth from a descending public pre-bounce reading."""
    if x is None or x[2] < TABLE_HEIGHT or x[4] >= 0. or x[5] >= 0.:
        return None
    t = (x[5] + np.sqrt(x[5] ** 2 + 2 * GRAVITY * (x[2] - TABLE_HEIGHT))) / GRAVITY
    return float(-x[1] - x[4] * t)


def advance(packet):
    """TT1132's gravity crossing cue, only when the plane remains ahead."""
    if packet is None or packet[4] >= -.85:
        return None
    before = packet[5] < -1. and packet[2] < 1.10
    lead = 0.
    if before:
        lead = max(0., (packet[5] + np.sqrt(max(0., packet[5] ** 2 +
                       2 * GRAVITY * (packet[2] - TABLE_HEIGHT)))) / GRAVITY)
    if packet[1] + lead * packet[4] <= -1.53:
        return None
    return archive.optics.views(np.asarray([packet]))[0].tolist()


def approach(pt, source, index, leg):
    w = pt['windows'][leg]
    c = pt['credit'][leg]
    d = pt['placements']['delivered'][leg]
    if c['legal'] != d['near_landed'] or pt['card']['id'] != pt['shot']['id']:
        raise ValueError(f'Inconsistent delivery {source}, point {index}, leg {leg}')
    ticks = w['ticks']
    onset = ticks[0]['x']
    contact = d['near_contact']
    bounce = d['near_bounce']
    terminal = next(e for e in pt['events'] if e['kind'] == 'point')
    stop = contact or terminal
    key = advance(ticks[6]['x']) if len(ticks) > 6 and stop['step'] > w['t'] + 6 else None
    depth = projected_depth(onset)
    outgoing = next((e for e in pt['events'] if contact and
                     contact['time'] <= e['time'] <= terminal['time'] and
                     e['kind'] == 'separation' and e.get('collider') == 'learner_racket'), None)
    if outgoing is not None and leg + 1 < len(pt['credit']):
        next_far = pt['placements']['delivered'][leg + 1]['far_contact']['time']
        if outgoing['time'] > next_far:
            raise ValueError(f'Separation follows the next response {source}, {leg}')
    return dict(source=str(source), point=index, leg=leg, launch=pt['card']['id'],
                fingerprint=archive.finger(pt['shot']), paid=c['legal'],
                speed=-bounce['velocity'][1], depth=-bounce['ball'][1],
                predicted_height=None if key is None else key[2] * archive.optics.CUT[2],
                predicted_x=None if key is None else key[1] * archive.optics.CUT[1],
                onset_speed=None if onset is None else -onset[4], onset_depth=depth,
                onset_height=None if onset is None else onset[2],
                touch=None if not contact else contact['ball'],
                pickup=None if not contact else contact['time'] - bounce['time'],
                outgoing_y=None if not outgoing else outgoing['velocity'][1],
                fault=None if c['legal'] else terminal['reason'],
                cutoff=ticks[6]['x'] if key is not None else None, key=key,
                body=None if key is None else body(ticks[6], ticks[5]).tolist())


def archive_rows(pins):
    summary = read(archive.SUMMARY, pins)
    pins[str(archive.PUBLIC)] = archive.digest(archive.PUBLIC)
    assert pins[str(archive.PUBLIC)] == summary['archive'][str(archive.PUBLIC)]
    rows = []
    paths = {p['source'] for p in summary['points']}
    for name in sorted(paths):
        path = Path(name)
        pins[name] = archive.digest(path)
        assert pins[name] == summary['pins'][name]
    for episode, entry in enumerate(summary['points']):
        source, i = entry['source'], entry['point']
        pt = point(source, i)
        assert len(pt['windows']) == len(pt['credit']) == len(pt['placements']['delivered'])
        for j in range(len(pt['windows'])):
            row = approach(pt, source, i, j)
            assert identity(row) == (entry['launch'], entry['fingerprint'])
            row.update(episode=episode, schedule=entry['schedule'])
            rows.append(row)
    with np.load(archive.PUBLIC) as f:
        assert [(r['episode'], r['leg'], r['paid']) for r in rows] == list(
            zip(f['episode'], f['leg'], f['paid'], strict=True))
        available = [i for i, r in enumerate(rows) if r['key'] is not None]
        np.testing.assert_allclose([rows[i]['key'] for i in available],
                                   f['key'][available], rtol=0, atol=1.e-11)
    return rows, summary['radius']


def repair_rows(rows, pins):
    summary = read(folder(1158)/'summary.json', pins)
    repairs = {}
    for item in summary['records']:
        path, i = Path(item['source']), item['row']
        z = read(path, pins, summary['pins'][str(path)])
        start = 1 if path.parent.name.startswith('tt953_') else 14
        prev, tick = z['history'][start+item['offset']-1:start+item['offset']+1]
        old = rows[i]
        assert not old['paid'] and z['replay']['legal']
        assert old['key'] is None or tick['x'] == old['cutoff']
        repairs[i] = dict(old, paid=True, body=None if old['key'] is None else body(tick, prev).tolist())
    assert len(repairs) == len({r['launch'] for r in repairs.values()}) == summary['n']
    return repairs


def pitch_rows(pins):
    root = folder(1211)
    plan = read(root/'protocol.json', pins)
    report = read(root/'summary.json', pins)
    assert report['protocol'] == archive.digest(root/'sequence.json')
    lessons = {(r['launch'], r['k']): r for r in report['lessons']}
    outputs = []
    for source in plan['paths']:
        game = read(Path(source), pins, plan['pins'][source])
        for i, pt in enumerate(game['points']):
            for j in range(1, len(pt['windows'])):
                if lesson := lessons.get((pt['shot']['id'], j)):
                    row = approach(pt, source, i, j)
                    assert row['paid'] and abs(row['outgoing_y'] - lesson['observed']) < 1.e-10
                    outputs.append(dict(row, powered=lesson['observed'] >= 2.8))
    assert len(outputs) == report['n']
    assert sum(r['powered'] for r in outputs) == report['powered']
    return outputs


def targets(study, pins):
    root = folder(study)
    manifest = read(root/'prior.json', pins)
    plan = root/'protocol.json'
    pins[str(plan)] = archive.digest(plan)
    assert manifest['protocol'] == pins[str(plan)]
    outputs = []
    for start, digest in enumerate(manifest['files']):
        source = root/f'prior-{start:02}.json.gz'
        game = read(source, pins, digest)
        assert game['protocol'] == manifest['protocol'] and game['complete'] and game['index'] == start
        for i, pt in enumerate(game['points']):
            for j in range(1, len(pt['windows'])):
                row = approach(pt, source, i, j)
                outputs.append(dict(row, panel=study, start=start))
    assert len(outputs) == manifest['coverage']['answered']
    return outputs


def lessons(rows, pins):
    rapid = read(folder(1210)/'protocol.json', pins)
    onset = read(folder(1210)/'summary.json', pins)
    pitch = read(folder(1212)/'summary.json', pins)
    teacher = read(folder(1245)/'summary.json', pins)
    joint = read(folder(1246)/'summary.json', pins)
    for study, summary in [(1210, onset), (1212, pitch), (1245, teacher), (1246, joint)]:
        plan = folder(study)/'protocol.json'
        pins[str(plan)] = archive.digest(plan)
        assert pins[str(plan)] == summary['protocol']
    t = 0
    for i, row in enumerate(rapid['rows']):
        if row['panel'] != 1189:
            continue
        r, a, p = rows[t], teacher['rows'][t], joint['rows'][t]
        assert (r['source'], r['point'], r['leg'], r['launch'], r['paid']) == (
            row['path'], row['j'], row['k'], a['id'], a['before'])
        assert (p['launch'], p['outcomes'][0], a['i'], p['i']) == (r['launch'], r['paid'], t, t)
        assert onset['records'][i][0] == pitch['records'][i][0] == r['paid']
        r['trials'] = dict(index=t, onset=onset['records'][i], pitch=pitch['records'][i],
                           teacher=a['after'], joint=p['outcomes'])
        t += 1
    assert t == len(rows)


def fast_deep(r):
    return r['speed'] >= SPEED and r['depth'] >= DEPTH


def low(r):
    return r['predicted_height'] is not None and r['predicted_height'] < HEIGHT


def public_fast_deep(r):
    return r['onset_depth'] is not None and r['onset_depth'] >= .65 and r['onset_speed'] >= 4.4


def counts(rows):
    return dict(approaches=len(rows), paid=sum(r['paid'] for r in rows),
                launches=len({identity(r) for r in rows}),
                paid_launches=len({identity(r) for r in rows if r['paid']}),
                usable_at_six=sum(r['key'] is not None for r in rows))


def audit(rows):
    conditions = {
        'all': lambda r: True,
        'fast': lambda r: r['speed'] >= SPEED,
        'deep': lambda r: r['depth'] >= DEPTH,
        'projected_low': low,
        'fast_deep': fast_deep,
        'fast_deep_projected_low': lambda r: fast_deep(r) and low(r),
        'fast_deep_contact_under_1m': lambda r: fast_deep(r) and r['touch'] and r['touch'][2] < 1.,
        'fast_deep_contact_under_95cm': lambda r: fast_deep(r) and r['touch'] and r['touch'][2] < .95,
        'pickup_under_150ms': lambda r: r['pickup'] is not None and r['pickup'] < .15,
        'public_fast_deep': public_fast_deep,
        'public_fast_deep_and_measured': lambda r: public_fast_deep(r) and fast_deep(r),
    }
    return {name: counts([r for r in rows if predicate(r)]) for name, predicate in conditions.items()}


def distinct_neighbors(row, bank, radius, scale=None, body_limit=None):
    """Count each independent earlier launch once after censoring both identifiers."""
    candidates = [r for r in bank if disjoint(row, r) and r['key'] is not None]
    if row['key'] is None or not candidates:
        return dict(nearest=None, near=0, ready=None if scale is None else 0)
    optical = cdist([row['key']], [r['key'] for r in candidates])[0]
    close = optical <= radius
    nearby = {identity(r) for r, ok in zip(candidates, close, strict=True) if ok}
    ready = None
    if scale is not None:
        residuals = (np.asarray([r['body'] for r in candidates]) - row['body']) / scale
        mismatch = np.sqrt(np.mean(residuals ** 2, axis=1))
        ready = len({identity(r) for r, ok in zip(candidates, close & (mismatch <= body_limit), strict=True)
                     if ok})
    return dict(nearest=float(optical.min()), near=len(nearby), ready=ready)


def body_reference(rows, radius):
    """Empirical body tolerance from distinct successful practice launches with close optics."""
    paid = [r for r in rows if r['paid'] and r['key'] is not None]
    values = np.asarray([r['body'] for r in paid])
    lower, upper = np.percentile(values, [10, 90], axis=0)
    scale = np.maximum(upper - lower, .001)
    optical = cdist([r['key'] for r in paid], [r['key'] for r in paid])
    body_dist = cdist(values / scale, values / scale) / np.sqrt(values.shape[1])
    allowed = [[disjoint(a, b) for b in paid] for a in paid]
    distances = np.where((optical <= radius) & allowed, body_dist, np.inf).min(axis=1)
    finite = distances[np.isfinite(distances)]
    return scale, float(np.percentile(finite, 90)), len(finite)


def rank_donors(target, donors, radius, scale, body_limit):
    """Pick two public-only rankings, with ties resolved by archive order."""
    distances = []
    for donor in donors:
        if not disjoint(target, donor):
            continue
        optical = np.linalg.norm(np.asarray(target['key']) - donor['key'])
        residual = (np.asarray(target['body']) - donor['body']) / scale
        readiness = np.sqrt(np.mean(residual ** 2))
        combined = np.hypot(optical / radius, readiness / body_limit)
        distances.append(dict(i=donor['i'], launch=donor['launch'], fingerprint=donor['fingerprint'],
                              optical=float(optical), body=float(readiness), combined=float(combined)))
    if not distances:
        raise ValueError('No independent teacher donation')
    return {name: min(distances, key=lambda r: r[name]) for name in ('optical', 'combined')}


def gaps(rows, radius):
    failures = [r for r in rows if fast_deep(r) and not r['paid']]
    costs = {}
    for label in ('left', 'middle', 'right'):
        lane = [r for r in failures if label == (
            'left' if r['predicted_x'] < -.20 else 'right' if r['predicted_x'] > .20 else 'middle')]
        costs[label] = dict(misses=len(lane), seen=sum(r['coverage']['any_seen']['near'] > 0 for r in lane),
                            legal=sum(r['coverage']['legal_with_repairs']['near'] > 0 for r in lane),
                            ready=sum(r['coverage']['legal_with_repairs']['ready'] > 0 for r in lane))
    return dict(lanes=costs, radius_sensitivity={
        str(factor): sum(r['coverage']['legal_with_repairs']['nearest'] <= factor * radius
                         for r in failures) for factor in (.75, 1., 1.25)})


def results():
    pins = {str(Path(__file__).resolve().relative_to(Path.cwd())): archive.digest(__file__),
            str(Path(archive.optics.__file__).resolve().relative_to(Path.cwd())): archive.digest(
                archive.optics.__file__)}
    original, radius = archive_rows(pins)
    repairs = repair_rows(original, pins)
    specialist = pitch_rows(pins)
    ids = {r['launch'] for r in original}
    fingerprints = {r['fingerprint'] for r in original}
    added = [r for r in specialist if r['launch'] not in ids and r['fingerprint'] not in fingerprints]
    history = original + added
    paid = [r for r in history if r['paid']]
    enriched = paid + list(repairs.values())
    scale, body_limit, calibrated = body_reference(original, radius)
    panel_rows = {study: targets(study, pins) for study in PANELS}
    lessons(panel_rows[1189], pins)
    pools = dict(practice=original, repairs=list(repairs.values()), specialist=specialist,
                 specialist_new_launches=added, available=enriched,
                 earned_teacher=[dict(r, paid=True) for r in panel_rows[1189] if r['trials']['teacher']])
    for group in panel_rows.values():
        for row in group:
            row['coverage'] = {
                'any_seen': distinct_neighbors(row, history, radius),
                'legal': distinct_neighbors(row, paid, radius, scale, body_limit),
                'legal_with_repairs': distinct_neighbors(row, enriched, radius, scale, body_limit),
                'legal_fast_deep': distinct_neighbors(row, [r for r in enriched if fast_deep(r)],
                                                      radius, scale, body_limit),
                'legal_fast_deep_low': distinct_neighbors(row, [r for r in enriched if fast_deep(r) and low(r)],
                                                          radius, scale, body_limit),
                'tt1189_teacher': distinct_neighbors(row, pools['earned_teacher'], radius),
            }
    stats = {name: audit(entries) for name, entries in pools.items()}
    stats['TT1155_ongoing'] = audit([r for r in original if r['leg'] > 0])
    stats['TT1155_low_schedule'] = audit([r for r in original if r['schedule'] == 'low'])
    stats.update({study: audit(entries) for study, entries in panel_rows.items()})
    return dict(pins=pins, cutoffs=dict(radius=radius, body_scale=scale.tolist(), body_limit=body_limit,
                                      body_calibration=calibrated),
                stats=stats, gaps={study: gaps(rows, radius) for study, rows in panel_rows.items()},
                arrivals=panel_rows)


def run():
    report = results()
    ROOT.mkdir(exist_ok=True)
    archive.write(ROOT/'summary.json', report)
    for name, sections in report['stats'].items():
        print(name, *(sections[k] for k in ('all', 'fast_deep', 'fast_deep_projected_low')), flush=True)


if __name__ == '__main__':
    run()
