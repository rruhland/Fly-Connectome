"""CL906. Separate evidence about proximity from evidence about restitution."""
from collections import Counter
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import impulse_pairs as ip, visual_prediction_play as study, unassisted_score as shots

ROOT = Path('artifacts/cl906_impact_position')
HELD = (Path('artifacts/cl488_fresh_revision/online/live-0.json.gz'),
        Path('artifacts/cl523_rolling_mode/rolling/live-0.json.gz'))
RADIUS = .076


def eligible(r):
    return r['radius'] <= RADIUS and np.isfinite(r['w']).all()


def design(row, radius):
    x = row['X']
    return np.column_stack((x, x * (radius / RADIUS)**2))


def fit(rows, shuffle=False):
    radii = [r['radius'] for r in rows]
    if shuffle:
        np.random.default_rng(906).shuffle(radii)
    x = np.concatenate([design(r, a) for r, a in zip(rows, radii, strict=True)])
    y = np.concatenate([r['w'] - r['velocity'] for r in rows])
    return np.linalg.lstsq(x, y, rcond=None)[0].tolist()


def errors(rows, models):
    def error(r, weights):
        x = design(r, r['radius'])[:, :len(weights)]
        return np.linalg.norm(r['w'] - r['velocity'] - x @ weights)
    return {name: float(np.mean([error(r, w) for r in rows])) for name, w in models.items()}


def passes(panel):
    return all(panel['radial'] <= .9 * panel[k] for k in ('elastic', 'constant', 'shuffle'))


def counts(rows):
    return dict(encounters=len(rows), inside=sum(int(r['radius'] <= RADIUS) for r in rows),
                visible=sum(int(np.isfinite(r['w']).all()) for r in rows),
                scored=sum(int(eligible(r)) for r in rows))


def live(arm, files):
    with np.load(ip.sensor.gap.DATA) as z:
        shift = z['shift']
    audit = []
    for i, angle in enumerate(study.ANGLES):
        block = study.audit.load(study.path(3, i), files)
        assert block['role'] == 'online' and block['angle'] == angle
        for g in block['games']:
            obs = [o for p in g['points'] for o in p['obs']]
            for r, event in zip(g['requests'], shots.breakdown(g), strict=True):
                seq = obs[r['tick']:r['tick']+60]
                ticks = [dict(x=o[1], q=o[2]) for o in seq]
                s = ip.sensor.encounter(arm, shift, ticks)
                row = dict(stock=angle == 0, legal=event['legal'], contact=event['contact'],
                           encounter=s is not None, inside=False, visible=False,
                           ending=g['points'][-1]['terminal']['reason'] if not event['legal'] else None)
                if s is not None:
                    n, offset = s['n'], s['offset']
                    row['inside'] = bool(np.linalg.norm(offset - n*(n @ offset)) <= RADIUS)
                    out = [(k, h['x']) for k, h in enumerate(ticks) if k > s['time']
                           and h['x'] is not None and h['x'][4] > .85]
                    w = ip.sensor.labels(s['time'], 0, out)[0][1]
                    row['visible'] = bool(np.isfinite(w).all())
                audit.append(row)
    groups = []
    for stock in (True, False):
        for legal in (True, False):
            group = [r for r in audit if r['stock'] == stock and r['legal'] == legal]
            groups.append(dict(stock=stock, legal=legal, shots=len(group),
                **{k: sum(r[k] for r in group) for k in ('contact', 'encounter', 'inside', 'visible')},
                readable_inside=sum(r['inside'] and r['visible'] for r in group),
                inside_contact=sum(r['inside'] and r['contact'] for r in group),
                endings=dict(Counter(r['ending'] for r in group if r['ending'] and r['contact'])),
                no_contact=dict(Counter(r['ending'] for r in group if r['ending'] and not r['contact']))))
    return groups


def run():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    files = {Path(__file__), ROOT/'PROTOCOL.md', ip.sensor.gap.DATA, body.MODEL}
    files.update(Path(m.__file__) for m in (ip, ip.sensor, ip.sensor.gap, ip.sensor.gap.optical,
        ip.sensor.gap.optical.pass_check, ip.flow, ip.engine.motor, ip.engine.motor.cam,
        study, study.audit, shots, shots.audit, body))
    arm = body.Arm()
    panels = [list(ip.collect(arm, sources, files)) for sources in
              (ip.flow.SOURCES, (HELD[0],), (HELD[1],))]
    train = [r for r in panels[0] if eligible(r)]
    models = dict(elastic=[1., 1.], constant=ip.fit(train, False).tolist(),
                  radial=fit(train), shuffle=fit(train, True))
    results = {}
    for label, rows in zip(('train', 'CL488', 'CL523'), panels, strict=True):
        ids = {r['id'] for r in rows}
        if label != 'train':
            assert ids.isdisjoint(r['id'] for r in panels[0])
        results[label] = dict(launches=len(ids), won=counts([r for r in rows if r['won']]),
            lost=counts([r for r in rows if not r['won']]),
            errors=errors([r for r in rows if eligible(r)], models))
    report = dict(models=models, panels=results, coverage=live(arm, files),
                  passed=all(passes(results[k]['errors']) for k in ('CL488', 'CL523')),
                  cpu=process_time()-start)
    print(report)
    study.save(ROOT/'results.json', report, files)


if __name__ == '__main__':
    run()
