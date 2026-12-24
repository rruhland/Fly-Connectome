"""CL871. Paired intervention on provisional movement only."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from . import rebound_power as job

ROOT = Path('artifacts/cl871_lift_probe')
SCRIPT = 'lift_probe'
ROLES = ('more','less')
run,sim,room,donor = job.run,job.sim,job.room,job.donor


def path(g):
    return ROOT/f'part-{g}.json.gz'


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    batch = list(room.jobs(g))
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4], False)
    cutoff = json.loads(donor.pair.host.CAL.read_text())['cutoff_ms']
    rows = []
    with (room.view(g), donor.pair.host.delivery(cutoff),
          run.study.control.calibrated_engine(SCRIPT,(d for c,d in batch for _ in ROLES)) as engine):
        for case,d in batch:
            with run.exposure_cache.shared():
                for k in ROLES:
                    with donor.pair.stream(job.prev.wrap(engine,'center')) as act:
                        r = run.base.issue(run.arguments(case,k),job.begin(engine,g,k,None),act,model,59)
                    rows.append(r)
                    print(g,r['seed'],k,len(r['contacts']),r['end'],flush=True)
    sim.play.save(path(g),rows)
    return process_time()-start


if __name__=='__main__':
    start = process_time()
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(generate,room.ROOMS))+process_time()-start)
