"""CL891. Verify prefix agreement, optical switch, direct motor and sensor replay."""
import json
from pathlib import Path
import subprocess
from time import process_time
from unittest.mock import patch

from . import lift_credit as study, rebound_power_score as source
from .lift_credit import ROOT
from .rebound_power_score import job, base, audit, timing, run, sim, room, donor

ROLES = (*study.ROLES, 'plain','power')


def validate(r,old):
    first = r['role']=='early'
    initial, later = ('power','plain') if first else ('plain','power')
    change = audit.comparison.match(r,old[initial])
    count = 0
    for t in r['trace']:
        if change is not None and t['i']==change:
            assert t['effect']['n']>0
        if t['effect']['n']==0:
            assert t==old[initial]['trace'][t['i']+15]
        note = t['readout']
        if note:
            assert ('dual' in note)==(first==(t['effect']['n']==0))
            if 'dual' in note:
                source.validate(note)
                count += 1
    audit.comparison.match(r,old[later])
    return change,count


def verify(g):
    start = process_time()
    cases = study.previous.batch(g)
    seq = iter(sim.play.read(study.path(g)))
    saved = {(r['seed'],r['role']):r for r in sim.play.read(job.path(g))}
    mech = 'alternate' if run.alternate(g) else 'original'
    cost = json.loads(donor.pair.host.CAL.read_text())['cutoff_ms']
    records = []
    with (room.view(g),patch.object(sim.motor.long_offer,'LAST',59),
          patch.object(timing.face_response,'packets',lambda r: timing.packets(r,cost)),
          run.study.control.calibrated_engine(study.SCRIPT,(d for c,d in cases for _ in study.ROLES)) as engine,
          subprocess.Popen(['node',str(audit.PLANT),mech],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                           text=True) as actuator):
        for case,d in cases:
            seed = case[0]['seed']
            old = {k:saved[seed,k] for k in ('plain','power')}
            for k in study.ROLES:
                r = next(seq)
                assert (r['seed'],r['role'])==(seed,k)
                timing.timing(r,cost)
                base.hands(r)
                source.ref.validate(dict(r,role='center'))
                change,count = validate(r,old)
                play = job.prev.wrap(job.begin(engine,g,k,None),'center')
                view,info = audit.prior.verify(r,*run.arguments(case,k),play)
                if case[1] is None:
                    assert count==0
                    m = dict(seed=seed,allowed=any(t['started'] for t in view['trace']),
                             wrote=any(any(t['issued']) for t in view['trace']),**info)
                    hold = None
                else:
                    m = audit.full.measure(view,info,g)
                    m.update(movement={key:m[key] for key in ('actual','target')},
                             change=change,probes=count,hand=base.wrist(r))
                    hold = audit.hold.audit(r,actuator)
                records.append((k,m,hold))
    assert actuator.returncode==0 and next(seq,None) is None
    return records,process_time()-start


def grade(groups,waits,holds):
    d = audit.comparison.grade(groups,waits,holds,target='early')
    ref = d['effects']['plain']
    s = d['scores']
    checks = dict(early=ref['pair']['net']>=0 and ref['triple']['net']>0,
                  late=max(d['effects']['late'][k]['net'] for k in ('pair','triple'))>0,
                  edge=s['early']['ends'].get('edge',0)<=s['plain']['ends'].get('edge',0),
                  active=ref['active']['drop_best']>0,
                  permission=d['tests']['plain']['permission'] and s['early']['misses']<=s['plain']['misses'])
    split = {str(level):{k:audit.full.summary([r for r in rows if r['level']==level])
                         for k,rows in groups.items()} for level in (.72,.82)}
    return dict(d,checks=checks,passed=all(checks.values()),split=split)


def main():
    start = process_time()
    original = job.ROOT/'results.json'
    prior = json.loads(original.read_text())
    assert all(base.digest(k)==v for k,v in prior['hashes'].items())
    groups,waits,holds,cpu = base.collect(study.ROLES,verify,room.ROOMS)
    ids = {c[0]['seed'] for g in room.ROOMS for c,d in study.previous.batch(g)}
    for name, dest in [('groups',groups), ('waits',waits)]:
        for k in ('plain','power'):
            dest[k] = [r for r in prior[name][k] if r['seed'] in ids]
            assert [r['seed'] for r in dest[k]] == [r['seed'] for r in dest['early']]
    holds.extend(r for r in prior['holds'] if r['role'] in ('plain','power') and r['seed'] in ids)
    d = grade(groups,waits,holds)
    files = [Path(__file__),Path(study.__file__),Path(study.previous.__file__),Path(study.source.__file__),
             Path(source.__file__),Path('scripts/continual/lift_credit.cjs'),ROOT/'PROTOCOL.md',
             original,*[study.path(g) for g in room.ROOMS]]
    report = dict(d,groups=groups,waits=waits,holds=holds,
                  hashes={str(p.resolve().relative_to(Path.cwd())):base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(report,separators=(',',':'),allow_nan=False)+'\n')
    print(d['scores'],d['checks'])
    print('CPU',cpu+process_time()-start)


if __name__=='__main__':
    main()
