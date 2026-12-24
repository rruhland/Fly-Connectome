"""CL908. Generate training demonstrations away from all evaluation starts."""
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import free_intercept as fit, visual_prediction_play as play
from .free_intercept_trials import engine, load, digest, worker

ROOT = Path('artifacts/cl908_intercept_memory')
SOURCES = (fit.PRACTICE, Path('artifacts/cl523_rolling_mode/rolling/live-0.json.gz'),
           *(play.path(3, b) for b in range(8)))


def examples(files):
    seen = set()
    examples = []
    for src in SOURCES:
        for g in load(src, files)['games']:
            obs = [o for p in g['points'] for o in p['obs']]
            seen.update(p['card']['id'] for p in g['points'])
            for r in g['requests']:
                examples.append((np.asarray(r['choice']['f']), np.asarray(obs[r['tick']][3][:5])))
    return sorted(seen), examples


def variants(i, f):
    rng = np.random.default_rng([908, i])
    yield f
    for _ in range(7):
        k = f + rng.normal(size=6)*[.048, .033, .024, .18, .18, .22]
        k[2] = np.clip(k[2], .25, .665)
        yield k


def run(slot):
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    files = {Path(__file__), Path(body.__file__), Path(fit.__file__), ROOT/'PROTOCOL.md',
             Path(engine.__file__), engine.motor.BANK, body.MODEL, engine.forecast.optics.gap.DATA}
    ids, pairs = examples(files)
    speed = fit.speeds(load(fit.PRACTICE, files)['games'])
    arm, shift = body.Arm(), engine.load_shift()
    limits = engine.motor.Motor(False).limits[:, :5]
    rows = []
    for i in range(slot, len(pairs), 4):
        f, initial = pairs[i]
        for key in variants(i, f):
            z, cost = fit.solve(arm, shift, initial, speed, key, limits)
            tape = fit.rates(z[None], initial, speed, 60*key[2], limits)[0]
            t, q, _, v = fit.endpoints(z[None], initial, speed, 60*key[2])
            rows.append((key, np.r_[q[0]-initial, v[0], t[0, 0]-60*key[2]], tape, cost))
    out = ROOT/f'train-{slot}.npz'
    np.savez_compressed(out, **dict(zip(('keys', 'coordinates', 'rates', 'cost'), zip(*rows), strict=True)))
    files.add(out)
    worker._write(out.with_suffix('.json'), dict(ids=ids, n=len(rows), cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))
    print(slot, len(rows), flush=True)


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
