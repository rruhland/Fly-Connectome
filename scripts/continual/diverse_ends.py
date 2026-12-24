"""CL865. Longer CL864 episodes under the same policy and observations."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time

from . import body_diversity as job

ROOT = Path('artifacts/cl865_diverse_ends')
run, sim = job.run, job.sim


def tasks():
    for g in job.room.ROOMS:
        for r in sim.play.read(job.path(g)):
            if r['level'] is not None and r['end'] is None:
                yield g, r['seed'], r['role']


def path(seed, role):
    return ROOT/f'{seed}-{role}.json.gz'


def compare(row, old):
    assert row['seed'] == old['seed'] and row['role'] == old['role']
    assert row['prefix'] == old['prefix']
    assert old['trace'] == row['trace'][:len(old['trace'])]
    assert old['detections'] == row['detections'][:len(old['detections'])]
    assert len(row['contacts']) >= len(old['contacts'])
    for a, b in zip(old['contacts'], row['contacts']):
        assert all(b[k] == v for k, v in a.items() if k != 'rise')


def extend(task):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    g, seed, k = task
    case, delivery = next(x for x in job.room.jobs(g) if x[0][0]['seed'] == seed)
    old = next(r for r in sim.play.read(job.path(g)) if (r['seed'], r['role']) == (seed, k))
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4], False)
    cutoff = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    with (job.room.view(g), job.pair.host.delivery(cutoff),
          run.study.control.calibrated_engine(job.SCRIPT, iter([delivery])) as engine,
          job.pair.stream(engine) as act):
        r = run.base.issue(run.arguments(case, k), job.bind(engine, g, k), act, model, 899)
    # Use the archive representation for tuples in new sensor packets.
    compare(json.loads(json.dumps(r, allow_nan=False)), old)
    sim.play.save(path(seed, k), r)
    print(seed, k, len(r['contacts']), r['end'], flush=True)
    return process_time()-start


if __name__ == '__main__':
    start = process_time()
    with ProcessPoolExecutor(4) as pool:
        print('CPU', sum(pool.map(extend, tasks()))+process_time()-start)
