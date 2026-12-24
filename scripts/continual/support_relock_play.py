"""CL900. Simulated activation regression. No hardware guard modified."""
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import support_relock as test, active_ready_score as check
from .active_ready_score import job, trials, sim, study, audit
from .support_relock import ROOT


class Guard(test.identity_gap.Identity):
    def __init__(self):
        super().__init__()
        self.denied = False

    def observe(self, row, wrist, now):
        lock = self.gap.lock
        gate = super().observe(row, wrist, now)
        gate['reacquired'] = self.gap.lock is not lock
        if gate['reacquired']:
            self.denied = False
        if gate['evidence']:
            self.denied |= any(s is not None and s > .4*gate['departure'] for s in gate['shifts'])
        gate['proposed'] = gate['verified']
        if self.denied:
            self.allowed = gate['verified'] = False
        return gate


def run(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    files = {ROOT/'REPLAY.md', Path(__file__), Path(test.__file__), Path(check.__file__),
             Path(test.identity_gap.__file__), Path(test.separation.__file__)}
    previous = audit.load(trials.path(g), files)['rows']
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4], False)
    results = []
    with (patch.object(sim.motor.long_offer, 'LAST', 59), sim.play.engine('active_ready') as engine,
          job.view(g), patch.object(sim.motor.motion, 'Identity', Guard)):
        for old, case in zip(previous, trials.offers(g, files), strict=True):
            key, level, angle, j, role, estimate = case
            if role != 'broad':
                continue
            prefix = study.start(engine, key, estimate)
            assert prefix == old['prefix']
            with job.prepared(angle, level, prefix, key['sign']):
                r = sim.motor.offer(key, role, model, lambda header, obs:engine(None, obs))
            r.update(level=level, angle=angle, offer=j, prefix=prefix, estimate=estimate)
            with patch.object(study.ready, 'prepared', lambda *args:job.prepared(*args, key['sign'])):
                view, _ = check.prior.verify(r, *case, engine)
            if level is not None:
                assert old['trace'] == r['trace'] and old['contacts'] == r['contacts']
            else:
                assert not any(t['started'] or any(t['issued']) for t in view['trace'])
            results.append(dict(seed=key['seed'], level=level, identical=old['trace']==r['trace'],
                                started=any(t['started'] for t in r['trace']),
                                changed=sum(t['issued']!=prefix['origin'] for t in r['trace']),
                                original=sum(t['issued']!=prefix['origin'] for t in old['trace']),
                                gates=[d['gate'] for d in r['detections']]))
    assert len(results) == 4
    out = dict(rows=results, cpu=process_time()-start,
               pins={str(p.resolve().relative_to(Path.cwd())):audit.digest(p) for p in files})
    (ROOT/f'replay-{g}.json').write_text(json.dumps(out, allow_nan=False)+'\n')


if __name__ == '__main__':
    run(int(sys.argv[1]))
