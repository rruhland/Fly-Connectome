"""CL870. Matched controls on the original direct inverse of CL869."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time

from . import rebound_power as job

ROOT = Path('artifacts/cl870_rebound_controls')
run,sim,room,donor = job.run,job.sim,job.room,job.donor
ROLES = ('first','reflect','constant')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def retrieve(k,last):
    if last is None or k=='first':
        return last
    if k=='reflect':
        return max(.4,min(1.05,1.6-last))
    assert k=='constant'
    return .72


def originals(g):
    return {r['seed']:r for r in sim.play.read(job.path(g)) if r['role']=='carry'}


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    batch = list(room.jobs(g))
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4], False)
    cutoff = json.loads(donor.pair.host.CAL.read_text())['cutoff_ms']
    old = originals(g)
    rows = []
    state = dict.fromkeys(ROLES)
    # Only the header consumes calibration data. Supply it for new traces only.
    deliveries = []
    with (room.view(g),donor.pair.host.delivery(cutoff),
          run.study.control.calibrated_engine(job.SCRIPT,iter(deliveries)) as engine):
        for case,d in batch:
            previous = old[case[0]['seed']]
            cache = {previous['before']:('carry',previous)}
            with run.exposure_cache.shared():
                for k in ROLES:
                    incoming = retrieve(k,state[k])
                    if incoming in cache:
                        source,r = cache[incoming]
                    else:
                        source = None
                        deliveries.append(d)
                        with donor.pair.stream(job.prev.wrap(engine,'center')) as act:
                            r = run.base.issue(run.arguments(case,k),job.begin(engine,g,'carry',incoming),act,model,59)
                        cache[incoming] = (k,r)
                    lesson = job.save(r['trace'],None)
                    if lesson is not None and (state[k] is None or k!='first'):
                        state[k] = lesson
                    data = dict(role=k,before=incoming,after=state[k],source=source)
                    rows.append(data if source else dict(r,**data))
                    print(g,r['seed'],k,source,flush=True)
    sim.play.save(path(g),rows)
    return process_time()-start


if __name__=='__main__':
    start = process_time()
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(generate,room.ROOMS))+process_time()-start)
