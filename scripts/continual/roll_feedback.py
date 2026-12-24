"""CL867. Keep the side-camera centering comparator fixed in each arm."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from . import flight_error as prev

run, sim, donor = prev.run, prev.sim, prev.donor
ROOT = Path('artifacts/cl867_roll_feedback')
ROLES = ('table', 'follow', 'fixed', 'online', 'shift')
SCRIPT = 'roll_feedback'


def path(g):
    return ROOT/f'part-{g}.json.gz'


def begin(engine, g, k):
    start = donor.bind(engine, g, 'broad')
    def send(header, obs):
        return start(dict(header, method=k) if header is not None else None, obs)
    return send


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    batch = list(donor.room.jobs(g))
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4], False)
    cutoff = json.loads(donor.pair.host.CAL.read_text())['cutoff_ms']
    originals = iter(r for r in sim.play.read(prev.path(g)) if r['role'] == 'center')
    rows = []
    with (donor.room.view(g), donor.pair.host.delivery(cutoff),
          run.study.control.calibrated_engine(SCRIPT, (d for c, d in batch for _ in ROLES)) as engine):
        for (case, d), old in zip(batch, originals, strict=True):
            with run.exposure_cache.shared():
                for k in ROLES:
                    with donor.pair.stream(prev.wrap(engine, 'center')) as act:
                        r = run.base.issue(run.arguments(case, k), begin(engine, g, k),
                                           act, model, prev.last(case))
                    if k == 'table':
                        trace = json.loads(json.dumps(r['trace'], allow_nan=False))
                        for t in trace:
                            del t['roll']
                        assert trace == old['trace']
                    rows.append(r)
                    print(g, r['seed'], k, len(r['contacts']), r['end'], flush=True)
    sim.play.save(path(g), rows)
    return process_time()-start


if __name__ == '__main__':
    start = process_time()
    with ProcessPoolExecutor(4) as pool:
        print('CPU', sum(pool.map(generate, donor.room.ROOMS))+process_time()-start)
