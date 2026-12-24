"""CL922. Stop at the first eligible public reading or the cue."""
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import stroke_risk as risk
from .stroke_risk import states, camera, spatial, study, engine, worker, load, digest

ROOT = Path('artifacts/cl922_inward_evidence')


def read(packets):
    first = None
    for i, (x, cue) in enumerate(packets):
        if cue:
            return i, None
        if x is None or x[4] >= -.85:
            continue
        if first is None:
            first = i
        if i-first >= 4 and 0. < x[1] <= .55:
            try:
                return i, camera.flight(x)[0]
            except ValueError:
                return i, None
    raise ValueError('incomplete approach')


def main():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    files = {Path(__file__), ROOT/'PROTOCOL.md', body.MODEL, engine.forecast.optics.gap.DATA}
    files.update(Path(m.__file__) for m in (risk, study, states, risk.memory, camera, spatial, spatial.fit,
        engine, body, study.prior))
    arm, shift = body.Arm(), engine.load_shift()
    bank, excluded, _ = study.prior.training(files)
    evidence = load(risk.ROOT/'results.json', files)
    earlier, current = [], []
    for panel, path in enumerate(states.PANELS):
        records = iter(evidence['rows' if panel else 'previous'])
        for i, g in enumerate(load(path, files)['games']):
            p, = g['points']
            assert p['card']['id'] not in excluded
            obs = p['obs']
            for j, r in enumerate(g['requests']):
                if not j:
                    continue
                t = r['tick']
                credit = next(k for k in range(g['requests'][j-1]['tick']+1, t+1) if obs[k][0])
                at, x = read((obs[k][1], k == t) for k in range(credit, len(obs)))
                lead = t-credit-at
                assert lead >= 0
                pred = {}
                if panel and lead:
                    for role in risk.ROLES:
                        history = earlier if role == 'fixed' else current if role == 'cold' else earlier+current
                        if x is None:
                            pred[role] = .15
                            continue
                        f = risk.forecast(history, x)
                        gap = risk.radius(bank, arm, shift, np.array(obs[0][3]), f)
                        pred[role] = risk.predict(history, f, gap, role)
                b = next(records)
                assert (i, j) == (b['game'], b['leg']) and lead <= b['lead']
                row = dict(b, first=x.tolist() if x is not None else None, lead=lead,
                           early=pred if lead else b.get('decision', {}))
                (current if panel else earlier).append(row)
        assert next(records, None) is None
    summary = {}
    for n in (0, 1, 4):
        selected = [r for r in current if r['lead'] >= n]
        now = risk.grade(selected, 'early')
        first = risk.grade([b for r, b in zip(current, evidence['rows'], strict=True) if r['lead'] >= n], 'early')
        summary[str(n)] = dict(n=len(selected), faults=sum(r['fault'] for r in selected),
            defaults=sum(r['first'] is None and r['lead'] > 0 for r in selected), now=now, first=first)
        print(n, len(selected), summary[str(n)]['faults'], now['stats']['carry'], first['stats']['carry'])
    timely = summary['4']['now']['stats']['carry']
    worker._write(ROOT/'results.json', dict(summary=summary, rows=current, previous=earlier,
        passed=timely['true'] >= 12 and timely['false'] < timely['true'], cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()
