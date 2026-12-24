"""CL880. Verify commands and the difference in movement effects across responses."""
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import racket_drive as job, flight_lessons_score as audit

ROOT = job.ROOT


def summarize(rows, mode):
    records = [r[mode] for r in rows]
    a = np.array([r['awards'] for r in records])
    y = a[:, :, 0]
    assert not a[~y, 1:].any()
    first = np.array([r['game'] < 12 for r in rows])
    exit_v = np.array([r['exits'] for r in records if None not in r['exits']])
    return dict(hit=np.sum([r['hit'] for r in records], axis=0).tolist(),
                legal=y.sum(0).tolist(), stable=a.all(2).sum(0).tolist(),
                halves=[y[k].sum(0).tolist() for k in (first, ~first)],
                saved=(y & ~y[:, :1]).sum(0).tolist(), lost=(~y & y[:, :1]).sum(0).tolist(),
                triples=len(exit_v), median_change=np.median(exit_v-exit_v[:, :1], axis=0).tolist())


def passed(data):
    medium = data['medium']
    reg, (original, plus, minus) = data['stock']['legal'], medium['legal']
    stable = medium['stable']
    return (plus-original >= 4 and stable[1]-stable[0] >= 3 and plus > minus and
            all(pair[1] > pair[0] for pair in medium['halves']) and plus-original > reg[1]-reg[0])


def report():
    start = process_time()
    files = {Path(__file__), Path(audit.__file__), Path(job.__file__)}
    reference = audit.load(ROOT.parent/'cl658_effect_modes/results.json', files)['rows']
    trial = job.job
    limits = job.engine.motor.Motor(False).limits[:, :5]
    model = job.Drive(files, limits)
    train = trial.worker.training(files)
    rows = []
    cpu = 0.
    for slot in range(4):
        saved = audit.load(ROOT/f'case-{slot}.json.gz', files)
        cpu += saved['cpu']
        for case, r in zip(trial.cuts.cases(slot, files), saved['rows'], strict=True):
            s, p, tick, leg, req, _ = case
            ref = reference[len(rows)]
            assert (r['id'], r['leg']) == (p['card']['id'], leg)
            assert all(ref[k] == r[k] for k in ('id', 'leg', 'game', 'key'))
            assert r['stock']['awards'][0] == ref['awards'][0]
            tape = trial.cuts.command(train, p, tick, req)
            u = model.commands(s['ref'], np.asarray(r['key']), tape)
            np.testing.assert_array_equal(u, r['commands'])
            np.testing.assert_array_equal(u[:, :4], np.broadcast_to(tape[:4], u[:, :4].shape))
            a, b = r['stock'], r['medium']
            assert a['hit'] == b['hit']
            same = []
            for i in range(3):
                n = min(a['steps'][i], b['steps'][i])
                prefix = next((j for j in range(n) if a['q'][i][j] != b['q'][i][j]), n)
                assert prefix >= 4 and (a['hit'][i] or prefix == n)
                same.append(prefix)
            rows.append(dict(id=r['id'], game=r['game'], leg=leg, prefix=same,
                             **{k: {f: v for f, v in r[k].items() if f != 'q'} for k in job.LEVELS}))
    assert len(rows) == len(reference) == 93
    changed = [np.subtract(r['medium']['exits'][0], r['stock']['exits'][0]) for r in rows
               if r['medium']['exits'][0] and r['stock']['exits'][0]]
    summary = {mode: summarize(rows, mode) for mode in job.LEVELS}
    delta = np.median(changed, axis=0)
    assert delta[1] < 0
    result = dict(summary=summary, passed=passed(summary), rows=rows, paired=len(changed),
                  median_exit_change=delta.tolist(), cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())): audit.digest(p) for p in files})
    print(summary, result['passed'], result['cpu'], delta)
    trial.worker._write(ROOT/'results.json', result)


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    report()
