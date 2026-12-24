"""CL907. Reconstruct strokes from public inputs and compare at common starts."""
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import free_intercept_trials as trial
from .free_intercept_trials import ROOT, fit, load, engine, worker, cuts, digest

ROLES = ('original', 'interface', 'learned')


def summary(rows, key):
    baseline = np.array([r['original']['wins'] for r in rows])
    wins = np.array([r[key]['wins'] for r in rows])
    hits = np.array([r[key]['contacts'] for r in rows])
    assert (hits | ~wins).all()
    missing = np.array([not r['original']['contact'] for r in rows])
    before, after = baseline[:, 0], wins[:, 0]
    ids = lambda mask: [[r['id'], r['leg']] for r, use in zip(rows, mask, strict=True) if use]
    return dict(contacts=int(hits[:, 0].sum()), legal=int(after.sum()),
                stable3=int(wins[:, :3].all(1).sum()), stable5=int(wins.all(1).sum()),
                saved=ids(after & ~before), lost=ids(before & ~after),
                robust_saves=ids(wins.all(1) & ~before), robust_losses=ids(baseline.all(1) & ~wins.all(1)),
                new_contacts=ids(hits[:, 0] & missing), recovered=ids(after & missing),
                robust_recovered=ids(wins.all(1) & missing),
                variation=float(np.mean([r[key]['variation'] for r in rows])),
                turns=sum(r[key]['turns'] for r in rows))


def screen(rows):
    s = {k: summary(rows, k) for k in ROLES}
    a = s['learned']
    return dict(summary=s, passed=len(a['robust_saves']) >= 4 and bool(a['robust_recovered'])
                and a['stable5'] > s['interface']['stable5'])


def run():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    files = {Path(__file__), Path(trial.__file__), Path(fit.__file__), Path(body.__file__),
             body.MODEL, engine.motor.BANK, engine.forecast.optics.gap.DATA}
    cap = fit.speeds(load(fit.PRACTICE, files)['games'])
    limits = engine.motor.Motor(False).limits[:, :5]
    arm, shift = body.Arm(), engine.load_shift()
    train = worker.training(files)
    cpu = 0.
    all_rows = []
    for slot in range(4):
        data = load(ROOT/f'case-{slot}.json.gz', files)
        cpu += data['cpu']
        np.testing.assert_array_equal(data['cap'], cap)
        for row, (_, p, t, j, r, h) in zip(data['rows'], cuts.cases(slot, files), strict=True):
            assert (row['id'], row['leg']) == (p['card']['id'], j)
            assert row['original']['legal'] == (j < p['offers']-1)
            assert row['original']['contact'] == (p['placements']['delivered'][j]['near_contact'] is not None)
            f = np.array(r['choice']['f'])
            initial = np.array(h['ref'][:5])
            for k in ROLES:
                z = row[k]
                assert z['legal'] == z['wins'][0] and z['contact'] == z['contacts'][0]
                if k == 'original':
                    tape = cuts.command(train, p, t, r)
                else:
                    speed = cap if k == 'learned' else .8*limits[0]
                    param, value = fit.solve(arm, shift, initial, speed, f, limits)
                    np.testing.assert_allclose(param, z['z'], atol=1.e-10)
                    np.testing.assert_allclose(value, z['cost'], atol=1.e-10)
                    tape = np.clip(fit.rates(param[None], initial, speed, 60*f[2], limits)[0], -.8, .8)
                assert int((tape[1:]*tape[:-1] < -1.e-5).sum()) == z['turns']
                np.testing.assert_allclose(abs(np.diff(tape, axis=0)).sum(), z['variation'], atol=1.e-9)
            all_rows.append(row)
    assert len(all_rows) == len({(r['id'], r['leg']) for r in all_rows}) == 93
    result = screen(all_rows)
    assert result['summary']['original']['legal'] == 69
    assert result['summary']['original']['stable3'] == 64
    for role, s in result['summary'].items():
        print(role, {k: len(v) if isinstance(v, list) else v for k, v in s.items()})
    print(result['passed'])
    worker._write(ROOT/'results.json', dict(result, cpu=cpu+process_time()-start, cap=cap.tolist(),
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    run()
