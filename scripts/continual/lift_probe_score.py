"""CL871. Pair on the starting observation. Only the evaluator inspects true flight."""
import json
from pathlib import Path
from statistics import median
import subprocess
from time import process_time
from unittest.mock import patch

import numpy as np

from . import lift_probe as study, rebound_power_score as source

ROOT,room,run,sim,donor = study.ROOT,study.room,study.run,study.sim,study.donor
job,base,audit,timing = study.job,source.base,source.audit,source.timing


def observed(trace):
    """Only public optical updates. Do not turn missing arrivals into zeros."""
    previous = None
    for t in trace:
        e = t['effect']
        if e['n']==2 and e['label']:
            if previous is None or not e['request'] or not t['started'] or t['stopped']:
                return None
            dt = e['request']['time']-previous
            return 1000*dt if 0 < dt < 14/30 else None
        if e['n']==1 and e['request']:
            previous = e['request']['time']
    return None


def validate(r):
    axis = np.array(source.LEVER)
    project = np.outer(axis,axis)/(axis@axis)
    factor = .5 if r['role']=='more' else -.5
    count = 0
    for t in r['trace']:
        note = t['readout']
        if note is None:
            continue
        active = t['opening'] is not None and t['effect']['n']==0
        assert ('originalChange' in note)==active
        if active:
            count += 1
            adjusted = (np.eye(3)+factor*project)@note['originalChange']
            np.testing.assert_allclose(adjusted,note['change'],atol=1e-11,rtol=0)
    return count


def verify(g):
    start = process_time()
    batch = list(room.jobs(g))
    seq = iter(sim.play.read(study.path(g)))
    old = {r['seed']:r for r in sim.play.read(job.path(g)) if r['role']=='plain'}
    mech = 'alternate' if run.alternate(g) else 'original'
    cost = json.loads(donor.pair.host.CAL.read_text())['cutoff_ms']
    records = []
    with (room.view(g),patch.object(sim.motor.long_offer,'LAST',59),
          patch.object(timing.face_response,'packets',lambda r: timing.packets(r,cost)),
          run.study.control.calibrated_engine(study.SCRIPT,(d for c,d in batch for _ in study.ROLES)) as engine,
          subprocess.Popen(['node',str(audit.PLANT),mech],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                           text=True) as actuator):
        for case,d in batch:
            rows = []
            for k in study.ROLES:
                r = next(seq)
                rows.append(r)
                timing.timing(r,cost)
                base.hands(r)
                source.ref.validate(dict(r,role='center'))
                n = validate(r)
                change = audit.comparison.match(r,old[r['seed']])
                if change is not None:
                    assert n>0
                play = job.prev.wrap(job.begin(engine,g,k,None),'center')
                view,info = audit.prior.verify(r,*run.arguments(case,k),play)
                if case[1] is None:
                    assert not n
                    m = dict(seed=r['seed'],allowed=any(t['started'] for t in view['trace']),
                             wrote=any(any(t['issued']) for t in view['trace']),**info)
                    hold = None
                else:
                    m = audit.full.measure(view,info,g)
                    h = r['contacts']
                    m.update(movement={key:m[key] for key in ('actual','target')},
                             change=change,probes=n,public=observed(r['trace']),
                             actual_ms=(h[2]['time']-h[1]['time'])*1000 if len(h)>2 else None,
                             departure=h[1]['outgoing'] if len(h)>1 else None)
                    hold = audit.hold.audit(r,actuator)
                records.append((k,m,hold))
            audit.comparison.match(*rows)
    assert actuator.returncode==0 and next(seq,None) is None
    return records,process_time()-start


def contrast(groups):
    rows = []
    for a,b in zip(groups['more'],groups['less'],strict=True):
        assert a['seed']==b['seed'] and a['gate']==b['gate']
        if a['gate'] is None:
            continue
        def delta(k):
            return a[k]-b[k] if None not in (a[k],b[k]) else None
        v,w = a['departure'],b['departure']
        rows.append(dict(seed=a['seed'],group=a['group'],public=delta('public'),actual=delta('actual_ms'),
                         speed=v[2]-w[2] if v and w else None,drift=abs(v[1])-abs(w[1]) if v and w else None))
    common = [r for r in rows if r['public'] is not None and r['actual'] is not None]
    def summary(k):
        vals = [r[k] for r in rows if r[k] is not None]
        return dict(n=len(vals),median=median(vals) if vals else None)
    measures = {k:summary(k) for k in ('public','actual','speed','drift')}
    checks = dict(coverage=len(common)>=.75*len(rows),time=False,sign=False,history=False)
    if common:
        a,b = [median(r[k] for r in common) for k in ('public','actual')]
        checks['time'] = min(abs(a),abs(b))>=15 and a*b>0
        checks['sign'] = sum(r['public']*a>0 for r in common)*3>2*len(common)
        def retained(g):
            left = [r for r in common if r['group']!=g]
            return bool(left) and all(median(r[k] for r in left)*a>0 for k in ('public','actual'))
        checks['history'] = all(retained(g) for g in room.ROOMS)
        measures['matched'] = dict(public=a,actual=b,agreement=sum(r['public']*r['actual']>0 for r in common))
    return dict(rows=rows,common=len(common),measures=measures,checks=checks,passed=all(checks.values()))


def main():
    start = process_time()
    original = job.ROOT/'results.json'
    prior = json.loads(original.read_text())
    assert all(base.digest(p)==h for p,h in prior['hashes'].items())
    groups,waits,holds,cpu = base.collect(study.ROLES,verify,room.ROOMS)
    groups['plain'] = prior['groups']['plain']
    waits['plain'] = prior['waits']['plain']
    holds.extend(h for h in prior['holds'] if h['role']=='plain')
    d = audit.comparison.grade(groups,waits,holds,target='more')
    for key in ('specific','improved','tests'):
        del d[key]
    files = [Path(__file__),Path(study.__file__),original,ROOT/'PROTOCOL.md',Path('scripts/continual/lift_probe.cjs'),
             *[study.path(g) for g in room.ROOMS]]
    hashes = {str(p.resolve().relative_to(Path.cwd())):base.digest(p) for p in files}
    c = contrast(groups)
    report = dict(d,contrast=c,groups=groups,waits=waits,holds=holds,hashes=hashes)
    (ROOT/'results.json').write_text(json.dumps(report,allow_nan=False,separators=(',',':'))+'\n')
    print(d['scores'],c['measures'],c['checks'])
    print('CPU',cpu+process_time()-start)


if __name__=='__main__':
    main()
