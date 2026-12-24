"""CL868. Evaluate the single-component corrections to a common 30-second limit."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
from time import process_time
from unittest.mock import patch

from . import flight_ends as tails, flight_error_score as first

job, run, sim = tails.job, tails.run, tails.sim
audit, timing = first.audit, first.timing


def verify(task):
    start = process_time()
    g, seed, k = task
    old = next(r for r in sim.play.read(job.path(g)) if (r['seed'], r['role']) == (seed, k))
    case, delivery = next(x for x in job.donor.room.jobs(g) if x[0][0]['seed'] == seed)
    row = sim.play.read(tails.path(seed, k))
    tails.prior.compare(row, old)
    cost = json.loads(job.donor.pair.host.CAL.read_text())['cutoff_ms']
    first.base.hands(row)
    timing.timing(row, cost)
    for m in row['detections']:
        w = m['wrist']
        if w and job.donor.room.missing(w['stamp'], seed+1):
            assert w['ball'] is None
    mech = 'alternate' if run.alternate(g) else 'original'
    with (job.donor.room.view(g), patch.object(sim.motor.long_offer, 'LAST', 899),
          patch.object(timing.face_response, 'packets', lambda r: timing.packets(r, cost)),
          run.study.control.calibrated_engine(job.donor.SCRIPT, iter([delivery])) as engine,
          subprocess.Popen(['node', str(audit.PLANT), mech], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                           text=True) as actuator):
        view, info = audit.prior.verify(row, *run.arguments(case, k), job.wrap(job.donor.bind(engine,g,'broad'),k))
        metrics = audit.full.measure(view, info, g)
        metrics['labels'] = first.validate(row)
        metrics['hand'] = first.base.wrist(row)
        hold = audit.hold.audit(row, actuator)
    assert actuator.returncode == 0
    return dict(role=k, record=metrics, expiry=hold), process_time()-start


def grade(groups):
    common = audit.full.strongest([r for rows in groups.values() for r in rows])
    scores = {k:audit.full.summary(rows) for k,rows in groups.items()}
    effects = {}
    for k,other in [('learn','center'),('learn','original'),('center','original')]:
        e = audit.full.compare(groups[k],groups[other],common)
        e['excluded'] = {str(r['seed']):{f:e[f]['net']-r[f] for f in ('active','band')} for r in e['records']}
        effects[k+'-'+other] = e
    advantage = all(effects['learn-'+k][f]['drop_best']>0
                    for k in ('center','original') for f in ('active','band'))
    return dict(scores=scores,effects=effects,advantage=advantage,omitted=common)


def main():
    start = process_time()
    files = [j.ROOT/'results.json' for j in (job,job.donor,tails.prior)]
    earlier,short,long = [json.loads(p.read_text()) for p in files]
    for data in (earlier,short,long):
        assert all(first.base.digest(p)==h for p,h in data['hashes'].items())
    tasks = list(tails.tasks())
    assert len(tasks)==6
    with ProcessPoolExecutor(4) as pool:
        runs,costs = zip(*pool.map(verify,tasks))
    groups = {}
    for k in ('original','center','learn'):
        if k == 'original':
            rows = short['groups']['broad']
            extensions = [r for r in long['extensions'] if r['role']=='broad']
            for g in job.donor.room.ROOMS:
                ref = [r for r in sim.play.read(job.donor.path(g)) if r['role']=='broad']
                new = [r for r in sim.play.read(job.path(g)) if r['role']=='original']
                for a,b in zip(ref,new,strict=True):
                    assert a['seed']==b['seed'] and a['prefix']==b['prefix']
                    for u,v in zip(a['trace'][:len(b['trace'])],b['trace'],strict=True):
                        assert all(v[field]==value for field,value in u.items())
        else:
            rows = earlier['groups'][k]
            extensions = [r for r in runs if r['role']==k]
        updated = {r['record']['seed']:r['record'] for r in extensions}
        assert set(updated)=={r['seed'] for r in rows if r['end'] is None}
        groups[k] = [updated.get(r['seed'],r) for r in rows]
    d = grade(groups)
    assert d['scores']['original']==long['scores']['broad']
    files += [Path(__file__),Path(tails.__file__),tails.ROOT/'PROTOCOL.md',
              *[tails.path(s,k) for g,s,k in tasks]]
    hashes = {str(p.resolve().relative_to(Path.cwd())):first.base.digest(p) for p in files}
    out = dict(d,groups=groups,expiries=[r['expiry'] for r in runs],hashes=hashes)
    (tails.ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,separators=(',',':'))+'\n')
    print(d['scores'],d['advantage'])
    print('CPU',sum(costs)+process_time()-start)


if __name__=='__main__':
    main()
