"""CL893. Recompute response and deadlines from issued commands and public readings."""
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import deadline_action as study, lift_credit_score as replay, moving_deadline as clock
from .deadline_action import ROOT
from .lift_credit_score import base, job, audit, room, donor, source


def validate(row, old):
    state = json.loads(donor.STATE.read_text())
    source.ref.source.posterior(row,'broad',state,True)
    fixed = np.array(state['broad']['mean']).reshape(3,8)
    origin = np.array(row['prefix']['origin'][1:4])
    u = np.array([t['issued'][1:4] for t in row['trace']])
    dif = np.diff(u,axis=0,prepend=u[:1])
    change = audit.comparison.match(row,old['plain'])
    count = 0
    for i,t in enumerate(row['trace']):
        n,e = t['readout'],t['effect']
        if not n:
            continue
        eligible = bool(e['n'] and not e['cue'] and e['request'])
        assert eligible == ('used' in n)
        if not eligible:
            continue
        count += 1
        w = fixed if row['role']=='fixed' else np.array(n['weights'])
        z = (np.array(t['encoder'])-origin)@clock.LEVER
        dz = clock.displacement(dif[i-8:i][::-1].T,w,n['h'])
        delta = 1. if row['role']=='clock' else 30*(z+dz)/e['request']['incoming']
        used = n['h']+delta
        if not 0<used<=14:
            used = n['h']
        np.testing.assert_allclose([delta,used],[n['delta'],n['used']],rtol=0,atol=1e-10)
        if count==1 and change is not None:
            assert change>=t['i']
    return change,count


def verify(g):
    with (patch.multiple(replay.study, ROOT=ROOT, ROLES=study.ROLES, SCRIPT=study.SCRIPT),
          patch.object(replay,'validate',validate)):
        return replay.verify(g)


def grade(groups,waits,holds):
    d = audit.comparison.grade(groups,waits,holds,target='learned')
    a = d['effects']['plain']
    own, plain = (d['motion'][k] for k in ('learned','plain'))
    checks = dict(early=a['pair']['net']>=0 and a['triple']['net']>0,
                  active=a['active']['drop_best']>0, band=a['band']['net']>=0,
                  permission=d['tests']['plain']['permission'] and own['misses']<=plain['misses'],
                  motion=own['motion']['actual']['jerk_per_speed']<=plain['motion']['actual']['jerk_per_speed']
                  and own['reversals_per_s']<=plain['reversals_per_s'],
                  settling=d['tests']['plain']['settling'])
    for k in ('fixed','clock'):
        net = [d['effects'][k][field]['net'] for field in ('pair','triple')]
        checks[k] = min(net)>=0 and max(net)>0
    return dict(d,checks=checks,passed=all(checks.values()))


def main():
    start = process_time()
    original = job.ROOT/'results.json'
    prior = json.loads(original.read_text())
    assert all(base.digest(k)==v for k,v in prior['hashes'].items())
    groups,waits,holds,cpu = base.collect(study.ROLES,verify,room.ROOMS)
    ids = {c[0]['seed'] for g in room.ROOMS for c,d in study.study.previous.batch(g)}
    for name, dest in [('groups',groups),('waits',waits)]:
        dest['plain'] = [r for r in prior[name]['plain'] if r['seed'] in ids]
        assert [r['seed'] for r in dest['plain']] == [r['seed'] for r in dest['learned']]
    holds.extend(r for r in prior['holds'] if r['role']=='plain' and r['seed'] in ids)
    d = grade(groups,waits,holds)
    files = [Path(__file__),Path(study.__file__),Path(study.study.__file__),Path(replay.__file__),
             Path(clock.__file__),Path('scripts/continual/deadline_action.cjs'),ROOT/'PROTOCOL.md',
             donor.STATE,original,*[study.path(g) for g in room.ROOMS]]
    report = dict(d,groups=groups,waits=waits,holds=holds,
                  hashes={str(p.resolve().relative_to(Path.cwd())):base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(report,separators=(',',':'),allow_nan=False)+'\n')
    print(d['scores'],d['checks'])
    print('CPU',cpu+process_time()-start)


if __name__=='__main__':
    main()
