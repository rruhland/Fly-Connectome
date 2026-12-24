"""CL908. Verify direct readout and report paired outcomes."""
from pathlib import Path
import sys
from time import process_time, perf_counter_ns
import numpy as np

from . import free_intercept_score as previous, intercept_memory_trials as trial
from .intercept_memory_trials import ROOT, cuts, load, engine, worker, memory, digest


def screen(rows):
    scores = {k: previous.summary(rows, k) for k in ('original', *memory.ROLES)}
    a, b = scores['integrated'], scores['original']
    passed = (a['legal'] >= b['legal']+4 and a['stable5'] > b['stable5']
              and a['variation'] <= b['variation'] and a['legal'] > scores['broken']['legal'])
    return dict(summary=scores, passed=passed)


def run():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__), Path(previous.__file__), Path(trial.__file__), engine.motor.BANK}
    bank, excluded, cpu = trial.training(files)
    limits = engine.motor.Motor(False).limits
    rows, times = [], []
    for slot in range(4):
        data = load(ROOT/f'case-{slot}.json.gz', files)
        cpu += data['cpu']
        for row, (_, p, t, j, r, h) in zip(data['rows'], cuts.cases(slot, files), strict=True):
            uid = p['card']['id']
            assert uid not in excluded and (uid, j) == (row['id'], row['leg'])
            f = np.asarray(r['choice']['f'])
            for role in memory.ROLES:
                before = perf_counter_ns()
                tape = memory.read(bank, f, np.asarray(h['ref']), limits, role)
                if role == 'integrated':
                    times.append((perf_counter_ns()-before)*1.e-6)
                z = row[role]
                assert z['stamp'] == trial.stamp(tape)
                assert z['legal'] == z['wins'][0] and z['contact'] == z['contacts'][0]
                assert z['turns'] == int((tape[1:]*tape[:-1] < -1.e-5).sum())
                assert z['variation'] == float(abs(np.diff(tape, axis=0)).sum())
            rows.append(row)
    assert len(rows) == len({(r['id'], r['leg']) for r in rows}) == 93
    result = screen(rows)
    for k, s in result['summary'].items():
        print(k, {a: len(b) if isinstance(b, list) else b for a, b in s.items()})
    print(result['passed'])
    worker._write(ROOT/'results.json', dict(result, cpu=cpu+process_time()-start,
        training=len(bank[0]), ms=np.percentile(times, [50, 99, 100]).tolist(),
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    run()
