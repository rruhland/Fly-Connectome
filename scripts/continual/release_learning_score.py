"""CL1502. Reconstruct the practiced motor and compare public-feedback histories."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from statistics import mean, median
import subprocess

import numpy as np

from . import pitch_bridge_audit as audit, release_learning as job, release_path as optics
from .release_learning import MODES, OFFERS, ROOT, digest


def verify(rows, g, mode):
    """Replay from saved optics. Camera generation and contacts are not replayed."""
    from . import renew_motion_score as score
    with job.condition(g, mode) as run:
        assert [r['offer'] for r in rows] == list(OFFERS)
        assert run.MODE == ('frozen' if mode == 'frozen' else 'local')
        score.check(rows, g, None)
        verify_count = audit.receipts(rows, run.play.job.run.alternate(g))
        camera = run.play.Calibration('online')
        slope = json.loads(run.play.PRIOR.read_text())['slope']
        previous, material = [0.]*5, .62
        for r, item in zip(rows, run.play.offers(g), strict=True):
            key, level, angle, j = item[0]
            assert all(r[k] == v for k, v in key.items())
            assert r['angle'] == angle and r['level'] == level
            assert r['release_z'] == .001*job.HEIGHTS[g][j]
            assert r['role'] == 'online' and len(r['warm']) == int(j == 0)
            assert r['framing']['applied'] == 0 and not r['calibration']
            assert r['x']['views'] is None and not r['x']['q']
            cue = camera.read(r['x'])
            lesson = run.play.throw.learn(r['detections'], slope)
            assert cue == r['cue'] and lesson == r['lesson']
            camera.update(r['x'], cue, lesson, r['prefix']['origin'])
            optical = run.memory.observe(r['detections'],
                                         [(t['obs']['now'], t['encoder']) for t in r['trace']])
            assert r['material_prior'] == material and r['material_lesson'] == optical
            material = run.memory.update(material, optical)
            audit.readiness(r, previous)
            previous = r['trace'][-1]['issued']
        return verify_count


def grade(row):
    active = audit.interval(row)
    allowed = [t['i'] for t in row['trace'] if t['obs']['allowed']]
    held = row['level'] is None
    invalid = bool(allowed and (held or min(allowed) < 0))
    if held:
        assert not active and not row['contacts']
    runs = [audit.powered(row['contacts'], m) for m in audit.MM]
    tail = None
    if active:
        segment = row['trace'][max(active):max(active)+5]
        if len(segment) == 5:
            assert all(t['issued'] == segment[0]['issued'] for t in segment)
            q = np.array([t['measured'] for t in segment])
            tail = float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())
    flight = [{k: hit[k] for k in ('time', 'speed', 'rise', 'radius', 'outgoing') if k in hit}
              for hit in row['contacts'][:3]]
    return dict(active=bool(active), invalid=invalid, thresholds=runs, hits=runs[2],
                contacts=len(row['contacts']), flight=flight, end=row['end'],
                body=row['local_body'], tail=tail)


def pair(g, rows):
    a, b = (rows[m] for m in MODES)
    seed, = {r['seed'] for r in rows.values()}
    j = a['offer']
    if j == 0:
        assert a == b
    # Check causality on the second offer, before paths can be affected by play.
    if j == 1:
        assert all(a[k] == b[k] for k in ('x', 'cue', 'prefix', 'warm', 'idle'))
        for t, u in zip(a['trace'], b['trace'], strict=True):
            assert t['obs'] == u['obs'] and t['encoder'] == u['encoder']
            if t['issued'] != u['issued']:
                break
    changed = [t['i'] for t, u in zip(a['trace'], b['trace'], strict=True)
               if t['issued'] != u['issued']]
    common = audit.interval(a) & audit.interval(b)
    drift, spin = job.launch(seed)
    return dict(seed=seed, g=g, offer=j, level=a['level'], style=job.style(g, j),
                height=a['release_z'], drift=drift if j != 8 else None,
                spin=spin.tolist() if j != 8 else None,
                first_change=changed[0] if changed else None,
                motion={m: audit.movement(r, common) for m, r in rows.items()},
                **{m: grade(r) for m, r in rows.items()})


def motion(rows, mode):
    paired = [r['motion'][mode] for r in rows if r['motion'][mode]]
    results = {}
    for kind in ('issued', 'measured'):
        values = [x[kind] for x in paired]
        seconds = sum(v['seconds'] for v in values)
        results[kind] = dict(seconds=seconds,
            **{key: sum(v[key] for v in values) for key in ('fast', 'reversals')},
            **{key: mean(v[key] for v in values if v[key] is not None)
               for key in ('jerk_per_speed', 'speed', 'concurrent')})
    tails = [r[mode]['tail'] for r in rows if all(r[m]['tail'] is not None for m in MODES)]
    results['tail'] = dict(n=len(tails), median=median(tails), peak=max(tails)) if tails else None
    return results


def contrast(rows):
    deltas = {r['seed']: r['online']['hits'] - r['frozen']['hits'] for r in rows}
    def net(subset):
        return sum(deltas[r['seed']] for r in subset)
    groups = [net(r for r in rows if r['g'] == g) for g in range(4)]
    phases = [net(r for r in rows if r['offer'] == j) for j in OFFERS[:-1]]
    return dict(gained=[i for i, d in deltas.items() if d > 0],
                displaced=[i for i, d in deltas.items() if d < 0],
                saved_hits=sum(max(0, d) for d in deltas.values()),
                lost_hits=sum(max(0, -d) for d in deltas.values()),
                recovered=[r['seed'] for r in rows if r['online']['hits'] and not r['frozen']['hits']],
                lost=[r['seed'] for r in rows if r['frozen']['hits'] and not r['online']['hits']],
                net=net(rows), without_best=net(rows)-max(0, max(groups)), groups=groups,
                release=phases[1]+phases[3], material=phases[2]+phases[4], restored=phases[4])


def summary(rows, mode):
    hits = [r[mode]['hits'] for r in rows]
    def total(key, value):
        return sum(r[mode]['hits'] for r in rows if r[key] == value)
    return dict(total=sum(hits), median=median(hits), runs=hits,
                groups=[total('g', g) for g in range(4)],
                offers=[total('offer', j) for j in OFFERS[:-1]],
                styles={s: total('style', s) for s in ('gentle', 'spinning')},
                levels={str(k): total('level', k) for k in job.LEVEL},
                reached=[sum(n >= k for n in hits) for k in (1, 2, 3, 4, 8)],
                thresholds=np.sum([r[mode]['thresholds'] for r in rows], axis=0).tolist(),
                missed=[r['seed'] for r in rows if not r[mode]['active']],
                motion=motion(rows, mode))


def checks(c, stats, pairs):
    a, b = (stats[m] for m in MODES)
    x, y = (s['motion']['measured'] for s in (a, b))
    return dict(distributed=c['without_best'] > 0, release=c['release'] > 0,
                material=c['material'] > 0, restoration=c['restored'] >= 0,
                preserved=not c['lost'], activated=set(a['missed']) <= set(b['missed']),
                grants=not any(r[m]['invalid'] for r in pairs for m in MODES),
                reversals=x['fast'] <= y['fast'], jerk=x['jerk_per_speed'] <= y['jerk_per_speed'])


def main():
    from . import renew_motion as base, renew_motion_score, ready_span_score
    src = base.ROOT / 'results.json'
    files = {Path(__file__), src, base.original.untouched.learner.MODEL, base.arm.PRIOR,
             Path('tests/test_release_learning.py')}
    for module in (audit, audit.motion, optics, optics.cover, optics.lens, renew_motion_score, ready_span_score):
        files.add(Path(module.__file__))
    for k, v in json.loads(src.read_text())['pins'].items():
        if k.startswith('scripts/'):
            assert digest(k) == v
            files.add(Path(k))
    recorded = subprocess.check_output(['git', 'show', optics.lens.DESK])
    real = optics.compare(recorded)
    receipts, generation, pairs = 0, 0., []
    tracks = {m: [] for m in MODES}
    for g in range(4):
        cost = ROOT / f'cost-{g}.json'
        metadata = json.loads(cost.read_text())
        generation += metadata['cpu']
        files.add(cost)
        for k, v in metadata['pins'].items():
            assert digest(k) == v
            files.add(Path(k))
        histories = {}
        for m in MODES:
            with gzip.open(job.path(g, m)) as f:
                rows = histories[m] = json.load(f)
            receipts += verify(rows, g, m)
            tracks[m].extend(optics.forecast({r['seed']: optics.lens.sim_marks(r['detections'])
                                               for r in rows if r['level'] is not None}))
        for i in range(len(OFFERS)):
            pairs.append(pair(g, {m: rows[i] for m, rows in histories.items()}))
    releases = [r for r in pairs if r['level'] is not None]
    stats = {m: summary(releases, m) for m in MODES}
    results = contrast(releases)
    criteria = checks(results, stats, pairs)
    coverage = {m: optics.summarize(t, real) for m, t in tracks.items()}
    doc = dict(stats=stats, contrast=results, checks=criteria, passed=all(criteria.values()),
               receipts=receipts, pairs=pairs, coverage=coverage,
               source=optics.lens.DESK, desk_hash=sha256(recorded).hexdigest(),
               pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in sorted(files)},
               generation_cpu=generation, cpu=generation+job.cpu())
    with (ROOT / 'results.json').open('x') as f:
        json.dump(doc, f, allow_nan=False)
        f.write('\n')
    print(stats, results, criteria, doc['cpu'])


if __name__ == '__main__':
    main()
