"""CL868. Longer CL866 episodes under the same policy and observations."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time

from . import flight_error as job, diverse_ends as prior

ROOT = Path('artifacts/cl868_flight_ends')
run, sim = job.run, job.sim


def tasks():
    for g in job.donor.room.ROOMS:
        for r in sim.play.read(job.path(g)):
            if r['role'] in ('center','learn') and r['level'] is not None and r['end'] is None:
                yield g, r['seed'], r['role']


def path(seed, role):
    return ROOT/f'{seed}-{role}.json.gz'


def extend(task):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    g, seed, k = task
    case, delivery = next(x for x in job.donor.room.jobs(g) if x[0][0]['seed'] == seed)
    old = next(r for r in sim.play.read(job.path(g)) if (r['seed'], r['role']) == (seed, k))
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4], False)
    cutoff = json.loads(job.donor.pair.host.CAL.read_text())['cutoff_ms']
    with (job.donor.room.view(g), job.donor.pair.host.delivery(cutoff),
          run.study.control.calibrated_engine(job.donor.SCRIPT, iter([delivery])) as engine,
          job.donor.pair.stream(job.wrap(engine,k)) as act):
        r = run.base.issue(run.arguments(case, k), job.donor.bind(engine, g, 'broad'), act, model, 899)
    # Use the archive representation for tuples in new sensor packets.
    prior.compare(json.loads(json.dumps(r, allow_nan=False)), old)
    sim.play.save(path(seed, k), r)
    print(seed, k, len(r['contacts']), r['end'], flush=True)
    return process_time()-start


if __name__ == '__main__':
    start = process_time()
    with ProcessPoolExecutor(4) as pool:
        print('CPU', sum(pool.map(extend, tasks()))+process_time()-start)
