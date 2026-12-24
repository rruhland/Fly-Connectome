"""CL870. Verify every reused and new offer, including the memory assignment."""
import json
from pathlib import Path
import subprocess
from time import process_time
from unittest.mock import patch

from . import rebound_controls as study, rebound_power_score as source

ROOT, room, run, sim, donor = study.ROOT, study.room, study.run, study.sim, study.donor
job, base, audit, timing = study.job, source.base, source.audit, source.timing
ROLES = ('plain','carry',*study.ROLES)


def verify(g):
    start = process_time()
    batch = list(room.jobs(g))
    seq = iter(sim.play.read(study.path(g)))
    old = study.originals(g)
    states = dict.fromkeys(study.ROLES)
    mech = 'alternate' if run.alternate(g) else 'original'
    cost = json.loads(donor.pair.host.CAL.read_text())['cutoff_ms']
    records = []
    with (room.view(g), patch.object(sim.motor.long_offer,'LAST',59),
          patch.object(timing.face_response,'packets',lambda r: timing.packets(r,cost)),
          run.study.control.calibrated_engine(job.SCRIPT,(d for c,d in batch for _ in study.ROLES)) as engine,
          subprocess.Popen(['node',str(audit.PLANT),mech],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                           text=True) as actuator):
        for case,d in batch:
            seed = case[0]['seed']
            cache = {'carry':old[seed]}
            for k in study.ROLES:
                delta = next(seq)
                r = dict(cache[delta['source']],**delta) if delta['source'] else delta
                cache[k] = r
                assert r['role']==k and r['seed']==seed
                prior = study.retrieve(k,states[k])
                assert r['before']==prior
                if r['source']:
                    assert prior==cache[r['source']]['before']
                timing.timing(r,cost)
                base.hands(r)
                source.ref.validate(dict(r,role='center'))
                learned = job.save(r['trace'],None)
                source.memory(dict(r,role='carry',after=prior if learned is None else learned),prior)
                if learned is not None and (states[k] is None or k!='first'):
                    states[k] = learned
                assert r['after']==states[k]
                change = audit.comparison.match(r,old[seed])
                if prior == old[seed]['before']:
                    assert change is None and r['trace']==old[seed]['trace']
                play = job.prev.wrap(job.begin(engine,g,'carry',prior),'center')
                view,info = audit.prior.verify(r,*run.arguments(case,k),play)
                if case[1] is None:
                    assert learned is None
                    m = dict(seed=seed,allowed=any(t['started'] for t in view['trace']),
                             wrote=any(any(t['issued']) for t in view['trace']),**info)
                    hold = None
                else:
                    m = audit.full.measure(view,info,g)
                    m.update(movement={key:m[key] for key in ('actual','target')},
                             phase=room.PHASE[case[3]],change=change,hand=base.wrist(r),
                             prior=prior,saved=states[k])
                    hold = audit.hold.audit(r,actuator)
                records.append((k,m,hold))
    assert actuator.returncode==0 and next(seq,None) is None
    return records,process_time()-start


def grade(groups,waits,holds):
    d,tests,subsets,effects = source.compare(groups,waits,holds,'carry')
    checks = {}
    for k in ('plain',*study.ROLES):
        rep = effects['repeat'][k]
        checks[k] = dict(early=source.nonnegative(rep) and max(rep['pair']['net'],rep['triple']['net'])>0,
                         total=rep['active']['drop_best']>0,switch=source.nonnegative(effects['switch'][k]),
                         permission=tests[k]['permission'] and d['scores']['carry']['misses']<=d['scores'][k]['misses'])
    checks['motion'] = {k:tests['plain'][k] for k in ('moving','settling')}
    return dict(d,phases=subsets,paired=effects,checks=checks,passed=all(all(v.values()) for v in checks.values()))


def main():
    start = process_time()
    original = job.ROOT/'results.json'
    prior = json.loads(original.read_text())
    assert all(base.digest(p)==h for p,h in prior['hashes'].items())
    groups,waits,holds,cpu = base.collect(study.ROLES,verify,room.ROOMS)
    for k in ('plain','carry'):
        groups[k] = prior['groups'][k]
        waits[k] = prior['waits'][k]
        holds.extend(h for h in prior['holds'] if h['role']==k)
    d = grade(groups,waits,holds)
    files = [Path(__file__),Path(study.__file__),original,ROOT/'PROTOCOL.md',
             *[study.path(g) for g in room.ROOMS]]
    hashes = {str(p.resolve().relative_to(Path.cwd())):base.digest(p) for p in files}
    report = dict(d,groups=groups,waits=waits,holds=holds,hashes=hashes)
    (ROOT/'results.json').write_text(json.dumps(report,allow_nan=False,separators=(',',':'))+'\n')
    print(d['scores'],d['checks'])
    print('CPU',cpu+process_time()-start)


if __name__=='__main__':
    main()
