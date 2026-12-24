"""CL865. Check the six extensions and preserve the original first-drop observations."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
from time import process_time
from unittest.mock import patch

from . import diverse_ends as tails, body_diversity_score as first

job, run, sim = tails.job, tails.run, tails.sim
audit, timing = first.audit, first.timing


def verify(task):
    start = process_time()
    g, seed, k = task
    old = next(r for r in sim.play.read(job.path(g)) if (r['seed'], r['role']) == (seed, k))
    case, delivery = next(x for x in job.room.jobs(g) if x[0][0]['seed'] == seed)
    row = sim.play.read(tails.path(seed, k))
    tails.compare(row, old)
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    first.base.hands(row)
    timing.timing(row, cost)
    for m in row['detections']:
        w = m['wrist']
        if w and job.room.missing(w['stamp'], seed+1):
            assert w['ball'] is None
    mech = 'alternate' if run.alternate(g) else 'original'
    with (job.room.view(g), patch.object(sim.motor.long_offer, 'LAST', 899),
          patch.object(timing.face_response, 'packets', lambda r: timing.packets(r, cost)),
          run.study.control.calibrated_engine(job.SCRIPT, iter([delivery])) as engine,
          subprocess.Popen(['node', str(audit.PLANT), mech], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                           text=True) as actuator):
        view, info = audit.prior.verify(row, *run.arguments(case, k), job.bind(engine, g, k))
        metrics = audit.full.measure(view, info, g)
        metrics['prediction'] = first.posterior(row, k, json.loads(job.STATE.read_text()), True)
        hold = audit.hold.audit(row, actuator)
    assert actuator.returncode == 0
    return dict(role=k, record=metrics, expiry=hold), process_time()-start


def grade(groups):
    common = audit.full.strongest([r for rows in groups.values() for r in rows])
    scores = {k: audit.full.summary(v) for k, v in groups.items()}
    effects = {k: audit.full.compare(groups['broad'], v, common) for k, v in groups.items() if k != 'broad'}
    for v in effects.values():
        for field in audit.full.FIELDS:
            changes = [sum(t[field] for t in v['records'] if t['group'] == g) for g in job.room.ROOMS]
            v[field].update(by_group=changes, drop_best_group=v[field]['net']-max(changes))
    return scores, effects


def report():
    start = process_time()
    source = job.ROOT/'results.json'
    before = json.loads(source.read_text())
    assert all(first.base.digest(p) == h for p, h in before['hashes'].items())
    tasks = list(tails.tasks())
    assert len(tasks) == 6
    with ProcessPoolExecutor(4) as pool:
        runs, costs = zip(*pool.map(verify, tasks))
    records = {(t['role'], t['record']['seed']): t['record'] for t in runs}
    groups = {k: [records.get((k, v['seed']), v) for v in rows] for k, rows in before['groups'].items()}
    scores, effects = grade(groups)
    decision = first.decide(scores, effects, before['motion'], before['settle'])
    files = [source, Path(__file__), Path(tails.__file__), tails.ROOT/'PROTOCOL.md',
             *[tails.path(s, k) for g, s, k in tasks]]
    out = dict(scores=scores, effects=effects, **decision, extensions=runs,
               hashes={str(p.resolve().relative_to(Path.cwd())): first.base.digest(p) for p in files})
    (tails.ROOT/'results.json').write_text(json.dumps(out, allow_nan=False, separators=(',', ':'))+'\n')
    print(scores, decision)
    print('CPU', sum(costs)+process_time()-start)


if __name__ == '__main__':
    report()
