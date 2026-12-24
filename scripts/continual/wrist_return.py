"""CL861. Deliver only wrist detections already paired to the side frames."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import host_delivery as host

run, sim = host.run, host.sim
ROOT = Path('artifacts/cl861_wrist_return')
SCRIPT = 'wrist_return'
ROLES = ('play', 'line', 'raw', 'wrong')


def path(g):
    return ROOT/f'part-{g}.json.gz'


@contextmanager
def stream(engine):
    pending = []
    motion = sim.motor.motion

    class Observe(motion.Identity):
        def observe(self, row, wrist, now):
            pending.append(wrist)
            return super().observe(row, wrist, now)

    def send(header, sample):
        assert header is None and len(sample['samples']) == len(pending)
        sample['hand'] = pending.copy()
        pending.clear()
        return engine(None, sample)
    with patch.object(motion, 'Identity', Observe):
        yield send
    assert not pending


def trial(g, case, role, engine, model, last):
    with stream(engine) as act:
        return run.base.issue(run.arguments(case, role), run.bind(engine, g, role, []),
                              act, model, last)


def compare(row, old):
    assert row['prefix'] == old['prefix']
    for a, b in zip(row['trace'][:75], old['trace'], strict=True):
        assert all(a[k] == v for k, v in b.items() if k != 'obs')
        assert {k: v for k, v in a['obs'].items() if k != 'hand'} == b['obs']


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    batch = host.jobs(g)
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4], False)
    original = sim.play.read(host.path(g))
    cutoff = json.loads(host.CAL.read_text())['cutoff_ms']
    rows = []
    calibrated = run.study.control.calibrated_engine
    with (run.view(g), host.delivery(cutoff),
          calibrated(SCRIPT, (d for c, d in batch for _ in ROLES)) as engine):
        for (case, d), old in zip(batch, original, strict=True):
            with run.exposure_cache.shared():
                for role in ROLES:
                    row = trial(g, case, role, engine, model, 59 if case[1] is None else 239)
                    if case[1] is not None and row['end'] is None:
                        with calibrated(SCRIPT, iter([d])) as extra:
                            long = trial(g, case, role, extra, model, 899)
                        assert row['trace'] == long['trace'][:len(row['trace'])]
                        row = long
                    if role == 'play':
                        compare(row, old)
                    rows.append(row)
                    print(g, row['seed'], role, len(row['contacts']), row['end'], flush=True)
    sim.play.save(path(g), rows)
    return process_time()-start


if __name__ == '__main__':
    start = process_time()
    with ProcessPoolExecutor(4) as pool:
        print('CPU', sum(pool.map(generate, (0, 1, 2, 3, 4, 5)))+process_time()-start)
