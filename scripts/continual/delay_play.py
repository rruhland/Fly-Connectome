"""CL924. Close the loop on CL918 predictions in the CL902 setup."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import ready_response as base, pending_travel as fit
from .ready_response import job, sim, study, audit

ROOT = Path('artifacts/cl924_delay_play')
ROLES = ('generic', 'table', 'locked')
SCRIPT = Path(__file__).with_suffix('.cjs')


def path(g):
    return ROOT/f'games-{g}.json.gz'


def cases(g, files):
    archive = audit.load(base.path(g), files)
    for key, level, angle, j in base.offers(g):
        r = archive['rows'][4+j]
        assert r['role'] == 'cold' and all(r[k] == v for k, v in key.items())
        yield key, level, angle, j, r


@contextmanager
def player(g, role, table):
    with patch.dict(os.environ, CL924_ROLE=role, CL902_LAG=str(g%2), CL924_TABLE=json.dumps(table)), \
            sim.play.engine('delay_play') as engine:
        yield engine


def run(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    files = {Path(__file__), SCRIPT, ROOT/'PROTOCOL.md', Path(base.__file__), base.SCRIPT,
             job.SCRIPT, SCRIPT.with_name('desk_response.cjs')}
    table = audit.load(fit.ROOT/'results.json.gz', files)['prior']
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4], False)
    batch = list(cases(g, files))
    rows = []
    with base.setup(g):
        for role in ROLES:
            with player(g, role, table) as engine:
                for key, level, angle, j, old in batch:
                    estimate = old['estimate']
                    prefix = study.start(engine, key, estimate)
                    assert prefix == old['prefix']
                    with job.prepared(angle, level, prefix, key['sign']):
                        r = sim.motor.offer(key, role, model, lambda header, obs: engine(None, obs))
                    r.update(level=level, angle=angle, offer=j, prefix=prefix, estimate=estimate)
                    rows.append(r)
                    print(g, role, j, len(r['contacts']), flush=True)
    sim.play.save(path(g), dict(rows=rows, cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())): audit.digest(p) for p in files}))


if __name__ == '__main__':
    run(int(sys.argv[1]))
