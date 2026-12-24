"""CL869. Carry one public coefficient across fresh simulated setups."""
from concurrent.futures import ProcessPoolExecutor
import json
from time import process_time

from . import power_rooms as room, flight_error as prev

ROOT, sim, run, donor = room.ROOT, prev.sim, prev.run, prev.donor
SCRIPT = 'rebound_power'
ROLES = ('plain','power','carry','both','wrong')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def begin(engine, g, k, memory):
    start = donor.bind(engine,g,'broad')
    def send(header,obs):
        return start(dict(header,method=k,memory=memory) if header is not None else None,obs)
    return send


def save(trace, memory):
    for t in trace:
        if t['started'] and not t['stopped'] and t['effect']['ratio'] is not None:
            return t['effect']['ratio']
    return memory


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    batch = list(room.jobs(g))
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4], False)
    cutoff = json.loads(donor.pair.host.CAL.read_text())['cutoff_ms']
    rows = []
    state = dict.fromkeys(ROLES)
    with (room.view(g), donor.pair.host.delivery(cutoff),
          run.study.control.calibrated_engine(SCRIPT,(d for c,d in batch for _ in ROLES)) as engine):
        for case,d in batch:
            with run.exposure_cache.shared():
                for k in ROLES:
                    with donor.pair.stream(prev.wrap(engine,'center')) as act:
                        r = run.base.issue(run.arguments(case,k),begin(engine,g,k,state[k]),act,model,59)
                    r['before'] = state[k]
                    r['after'] = state[k] = save(r['trace'],state[k])
                    rows.append(r)
                    print(g,r['seed'],k,len(r['contacts']),r['end'],r['before'],r['after'],flush=True)
    sim.play.save(path(g),rows)
    return process_time()-start


if __name__ == '__main__':
    start = process_time()
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(generate,room.ROOMS))+process_time()-start)
