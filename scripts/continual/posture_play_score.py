"""CL1748. Verify camera registration, static response and direct motion."""
from contextlib import nullcontext
import json
import math
from pathlib import Path
import sys

import numpy as np

from . import posture_play as play, adaptive_level_score as study
from .posture_play import model
from .adaptive_level_score import check, arc, src, read


def audit(rows, mode):
    """Reconstruct each inference from completed experiences only."""
    history, stored = [], []
    previous = 0.
    for r in rows:
        c = r['cue']
        vertical = [x['vertical'] for x in history if x['vertical'] is not None]
        biases = [x['wrist'] for x in history if x['wrist'] is not None]
        n = min(len(vertical), len(biases))
        assert c['support'] == n
        raw = c['previous']
        gain = np.clip((1+sum(x['q']*x['u'] for x in history))/
                       (1+sum(x['u']**2 for x in history)), .65, 1.35)
        if mode == 'unit':
            gain = 1.
        if n:
            target = (raw+np.median(biases)-np.median(vertical))/gain-raw
            goal = target**3/(target**2+.04+.16/n)
            if mode == 'reverse':
                goal *= -1
            previous = float(np.clip(np.clip(goal, previous-.8, previous+.8), -1.5, 1.5))
        np.testing.assert_allclose([c['shift'], c['estimate']-raw], previous, rtol=0, atol=1e-12)
        stored.append(dict(gain=float(gain), n=n, correction=previous))
        if mode == 'once' and n:
            continue
        prep = r['prefix']['prep'][-1]
        u, q = [sum(prep[k][1:4]) for k in ('issued', 'encoder')]
        side = r['leveling']
        parts = [p for marks, radius in model.resting_pitch.flights(r['detections'])
                 if (p := model.resting_pitch.component(marks, radius, False))]
        axis = side['angle']-math.degrees(math.atan2(*np.sum(parts, axis=0))) if parts else None
        bias = side['raw']['angle']-q-raw if side['raw'] else None
        history.append(dict(vertical=axis, wrist=bias, q=q, u=u))
    return stored


def block(g, driver, certify=check.certify):
    timing = check.roster.ROOT/f'cost-flex-{g}.json'
    clock = json.loads(timing.read_bytes())['receipts']
    files = [Path(m.__file__) for m in (driver, play, model, study, check, check.check, check.old,
                                       check.audit, check.repeat, check.stop, check.baseline,
                                       check.job.law, arc, model.resting_pitch)]
    files.extend([timing, Path(__file__), Path(check.count.__code__.co_filename)])
    cost = 0.
    proof, batch, ends = {}, {}, {}
    with driver.base.config():
        for mode in driver.MODES:
            run = driver.base if mode in driver.recorded else driver
            f, p = run.ROOT/f'cost-{mode}-{g}.json', run.path(g, mode)
            files.extend((f, p))
            rec = json.loads(f.read_bytes())
            if run is driver:
                cost += rec['cpu']
            rows = batch[mode] = read(p)
            proof[mode] = study.verify(rows)
            original = mode in ('adapt', 'prior')
            proof[mode]['preparation'] = (study.audit if original else audit)(rows, mode)
            with nullcontext() if original else driver.reissue(rows):
                stats, ends[mode] = certify(g, mode, rows, rec, clock, run)
            proof[mode].update(stats)
        checks = check.compare(g, batch, ends)
        for j, item in enumerate(checks):
            for k, rows in batch.items():
                item[k]['calibration'] = study.metrics(rows[j])
                if j == 0:
                    assert batch['prior'][j]['trace'] == rows[j]['trace']
                    assert batch['prior'][j]['contacts'] == rows[j]['contacts']
    with (driver.ROOT/f'check-{g}.json').open('x') as f:
        json.dump(dict(rows=checks, proof=proof, cpu=cost+check.past.job.base.cpu(),
                       pins=src.pins(files)), f, allow_nan=False)
        f.write('\n')
    print('verified', driver.ROOT, g, flush=True)


if __name__ == '__main__':
    driver = play.Driver(sys.argv[1])
    block(int(sys.argv[2]), driver) if len(sys.argv) == 3 else study.finalize(driver)
