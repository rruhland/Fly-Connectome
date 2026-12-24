"""CL898. First offers with persistent simulated actuator and blade state."""
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
from . import active_ready as job
from .active_ready import ROOT, ROLES, panel, sim, study, audit


def path(g):
    return ROOT/f'games-{g}.json.gz'


def offers(g, files):
    cal = audit.load(ROOT/'observations.json', files)
    assert cal['passed']
    for key, level, angle, j in job.cases(g):
        r = cal['records'][4*g+j]
        assert r['seed'] == key['seed'] and angle == r['angle']
        for role in ROLES:
            yield key, level, angle, j, role, r['prediction'][role]


def run(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    files = {Path(__file__), Path(job.__file__), job.SCRIPT, Path(study.ready.__file__),
             Path(sim.motor.__file__), Path(sim.play.__file__)}
    files.update(job.SCRIPT.with_name(name+'.cjs') for name in
                 ('body_level', 'learned_ready', 'flight_direction', 'common_lift'))
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4], False)
    rows = []
    with patch.object(sim.motor.long_offer, 'LAST', 59), sim.play.engine('active_ready') as engine, job.view(g):
        for key, level, angle, j, role, estimate in offers(g, files):
            prefix = study.start(panel.policy(engine, role), key, estimate)
            with job.prepared(angle, level, prefix, key['sign']):
                r = sim.motor.offer(key, role, model, lambda header, obs:engine(None, obs))
            rows.append(dict(r, level=level, angle=angle, offer=j, prefix=prefix, estimate=estimate))
            print(g, j, role, len(r['contacts']), flush=True)
    sim.play.save(path(g), dict(rows=rows, cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):audit.digest(p) for p in files}))


if __name__ == '__main__':
    run(int(sys.argv[1]))
