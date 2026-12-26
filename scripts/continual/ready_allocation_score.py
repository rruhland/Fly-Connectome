"""CL1563. Independent enumeration of the preparation and matched active audit."""
import gzip
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import flight_switch_score as comparison
from .ready_allocation import ROOT, PANEL, GROUPS, MODES, path, play

score = comparison.score
audit = score.audit
STEP = audit.STEP
LEVER = np.array([.282784, .309566, .237982])
PLAYERS = ('zero', *MODES)


def optimum(base, previous, response):
    """Exhaust the discrete feasible set at the original total pitch."""
    target = np.array(base[1:4])/STEP
    if (target > 0).any():
        return base
    last = np.array(previous[1:4])/STEP
    gain = LEVER*response
    candidates = [(a, b, int(sum(target)-a-b)) for a, b in product(range(-18, 1), repeat=2)]
    q = np.array(candidates)
    feasible = q[(q[:, 2] >= -18) & (q[:, 2] <= 0) & (abs(q-last) <= 30).all(1)]
    if not len(feasible):
        return base
    best = feasible[np.argmax(feasible@gain)]
    return [base[0], *(best*STEP).tolist(), base[4]]


def verify(rows, g, mode, receipts):
    from . import ready_span_score as span
    ordinary = span.panel.reference
    prepare = audit.readiness

    def check(row, previous):
        w = row['local_body']
        if mode == 'prior':
            w = rows[0]['local_body']
        if mode == 'exchange':
            w = [w[1], w[0], w[2]]

        def reference(estimate, last, cap):
            base = ordinary(estimate, last, cap)
            return base if mode == 'zero' else optimum(base, last, w)

        with patch.object(span.panel, 'reference', reference):
            return prepare(row, previous)

    def setup(group, clock, policy, frames):
        assert clock == play.FRAME and policy == 'zero'
        return play.condition(group, PANEL, policy, frames, [])

    with patch.object(audit, 'readiness', check):
        commands, count = score.inspect(rows, g, play.FRAME, 'zero', setup)
    for r, frames in zip(rows, receipts['frames'], strict=True):
        score.timing.verify(r, frames, play.FRAME)
    impacts = comparison.mechanical(PANEL, rows, receipts['contacts'])
    return dict(decisions=commands, receipts=count, impacts=impacts)


def geometry(station, cache, row, coef):
    """Static nominal CAD at recorded reads. Mounted face tilt from the drop model."""
    from . import arrival_posture as cad, cl1461_credit as model
    tape = row['prefix']['prep'] + row['trace']
    q = np.array([t['measured'] for t in tape])
    records = []
    for x in q:
        key = tuple(x)
        if key not in cache:
            cache[key] = station.inspect(cad.READY+np.deg2rad(x))
        records.append(cache[key])
    angles = np.array([r['q'] for r in records])
    margin = np.minimum(angles-station.limits[:, 0], station.limits[:, 1]-angles)
    z = np.asarray([r['center'][2] for r in records[60:]])
    release = next(i for i, t in enumerate(row['trace']) if t['i'] == 0)
    _, normal = model.pose(angles[60+release], 0., coef)
    # Gripper-relative mount. The unmounted face's local y points toward +world y.
    a = np.deg2rad(row['angle'])
    x, y, b = normal
    nz = np.cos(a)*b-np.sin(a)*y*b/np.hypot(x, b)
    tilt = float(np.rad2deg(np.arccos(np.clip(nz, -1, 1))))
    target = np.array(row['prefix']['origin'][1:4])/STEP
    gain = LEVER*row['local_body']*np.deg2rad(STEP)*1000
    room = float((34+np.minimum(target, 0))@gain)
    return dict(samples=len(tape), clearance=min(s['clearance'] for s in records),
                margin_deg=float(np.rad2deg(margin.min())), load=max(s['load'] for s in records),
                wrist_range_deg=[float(q[:, 3].min()), float(q[:, 3].max())],
                wrist_at_release=float(q[60+release, 3]), inclination_deg=tilt, predicted_mm=room,
                center_mm=(np.array(records[60+release]['center'])*1000).tolist(),
                stroke_mm=float(1000*(z[release:].max()-z[release])))


def movement(row, common, station, cache, coef):
    record = score.summarize(row, common)
    record['geometry'] = geometry(station, cache, row, coef)
    d = [x for x in row['detections'] if x['gate']['read'] <= .2]
    record['coverage'] = dict(detections=len(d), face=sum(x['face'] is not None for x in d),
                              ball=sum(x['ball'] is not None for x in d),
                              wrist=sum(x.get('wrist', {}).get('ball') is not None
                                        for x in d if x.get('wrist')))
    record['height_mm'] = [h['z']*1000 for h in row['contacts'][:3]]
    return record


def summarize(rows, mode):
    live = [r for r in rows if r['level'] is not None]
    releases = [r[mode] for r in live]
    hits = np.array([r['hits'] for r in releases])
    geometry = [r['geometry'] for r in releases]
    with patch.object(score.score, 'MODES', PLAYERS):
        motion = score.score.motion(live, mode)
    return dict(hits=int(hits.sum()), runs=hits.tolist(), median=float(np.median(hits)),
                per_attempt=hits.reshape(len(GROUPS), -1).sum(axis=0).tolist(),
                per_setup=hits.reshape(len(GROUPS), -1).sum(axis=1).tolist(),
                reached=[int((hits >= k).sum()) for k in (1, 2, 3, 4, 8)],
                gained=[r['seed'] for r in live if r[mode]['hits'] > r['zero']['hits']],
                displaced=[r['seed'] for r in live if r[mode]['hits'] < r['zero']['hits']],
                holds=sum(r[mode]['active'] for r in rows if r['level'] is None),
                waits=sum(not r['active'] for r in releases),
                ordinary=sum(r['ordinary'] for r in releases),
                thresholds=np.sum([v['thresholds'] for v in releases], axis=0).tolist(),
                prep_deg=sum(r['prep'] for r in releases), movement=motion,
                clearance=min(x['clearance'] for x in geometry),
                margin_deg=min(x['margin_deg'] for x in geometry),
                max_load=max(x['load'] for x in geometry),
                mean_tilt=float(np.mean([x['inclination_deg'] for x in geometry])),
                mean_room=float(np.mean([x['predicted_mm'] for x in geometry])),
                mean_stroke=float(np.mean([x['stroke_mm'] for x in geometry])),
                coverage={k:sum(r['coverage'][k] for r in releases) for k in releases[0]['coverage']})


def main():
    from . import arrival_posture as cad, cl1461_credit, ready_span_score as span, fast_impact
    from scripts.experimental import tt24_bounce as arena, tt19_so101 as arm, tt20_fixture, tt29_arm_clearance
    files = score.sources()+[Path(__file__), arena.MODEL_PATH, arm.SOURCE_MODEL,
                             *sorted((arm.ASSET_DIR/'assets').glob('*.stl')), cl1461_credit.KIN]
    files.extend(Path(v.__file__) for v in (span, span.panel, score, comparison, cad, fast_impact,
                                           cl1461_credit, arena, arm, tt20_fixture, tt29_arm_clearance))
    station, cache = cad.Station(), {}
    coef = np.array(fast_impact.constants()['coef']).reshape(-1, 2)
    records, checks, generation = [], {}, 0.
    for g in GROUPS:
        history, evidence = {}, {}
        for k in PLAYERS:
            p = play.ROOT/f'cost-{g}.json' if k == 'zero' else ROOT/f'cost-{k}-{g}.json'
            batch = json.loads(p.read_bytes())
            inputs = [Path(name) for name in batch['pins']]
            assert play.job.law.source.pins(inputs) == batch['pins']
            files.extend([p, *inputs])
            assert str(path(g, k)) in batch['pins']
            history[k] = json.loads(gzip.decompress(path(g, k).read_bytes()))
            receipts = batch['receipts'][PANEL]['zero'] if k == 'zero' else batch
            if k != 'zero':
                generation = max(generation, batch['cpu'])
            evidence[k] = verify(history[k], g, k, receipts)
        checks[g] = evidence
        assert history['carry'][0] == history['prior'][0]
        for i, j in enumerate(play.OFFERS):
            group = {k:h[i] for k, h in history.items()}
            base = group['zero']
            shared = set.intersection(*(audit.interval(r) for r in group.values()))
            if i == 0:
                for r in group.values():
                    assert all(r[k] == base[k] for k in ('x', 'cue', 'warm', 'idle', 'local_body'))
            modes = {k:movement(r, shared, station, cache, coef) for k, r in group.items()}
            records.append(dict(g=g, offer=j, seed=base['seed'], level=base['level'],
                                motion={k:v.pop('motion') for k, v in modes.items()}, **modes))
        print(g, len(cache), play.job.base.cpu(), flush=True)
    stats = {k:summarize(records, k) for k in PLAYERS}
    a, b = stats['carry'], stats['zero']
    after = {k:sum(s['per_attempt'][1:]) for k, s in stats.items()}
    advance = (a['hits'] > b['hits'] and a['reached'][1] > b['reached'][1] and not a['displaced']
               and not any(s['holds'] for s in stats.values())
               and a['movement']['measured']['fast'] <= b['movement']['measured']['fast'])
    credit = (after['carry'] > max(after['prior'], after['exchange'])
              and all(r['carry']['hits'] >= r['prior']['hits'] for r in records))
    out = dict(rows=records, checks=checks, stats=stats, advance=advance, credit=credit,
               after=after, pins=play.job.law.source.pins(files), generation=generation,
               audit=play.job.base.cpu())
    with (ROOT/'results.json').open('x') as f:
        json.dump(out, f, allow_nan=False)
        f.write('\n')
    print(stats, generation, out['audit'])


if __name__ == '__main__':
    main()
