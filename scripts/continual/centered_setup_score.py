"""CL1122. Audit each activation and all 13 held windows after setup."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import centered_setup as run, drifting_desk_score as before, settle_prediction as quiet
from . import follow_lift_score as matched
from .centered_setup import ROOT, ROLES, desk
from .one_setup_score import base,sim,full


def verify(task):
    g,centered = task
    branch = run if centered else desk
    t = process_time()
    blade = quiet.audit.blade
    def capture(world):
        result = blade(world)
        result['windows'] = quiet.windows(world)
        assert abs(result['path']-result['windows'][0]['path'])<1e-8
        return result
    with patch.object(before,'run',branch),patch.object(quiet.audit,'blade',capture):
        records,updates,startup,receipts,_ = before.verify(g)
    rows = sim.play.read(branch.path(g))
    first = rows[0]
    u = np.array([x['issued'] for x in first['warm']])
    assert np.array_equal(u,(branch if centered else run.source.base).calibration()[0])
    assert abs(np.diff(u,axis=0)).max()<=2*360/4096 and abs(u).max()<=30*360/4096
    for r in rows:
        assert all(t['issued']==r['prefix']['origin'] and not t['started'] for t in r['trace'][:15])
    start = first['warm']+first['idle']+first['prefix']['prep']+first['trace'][:1]
    startup['motion'] = {k:base.paired.measure(start,k) for k in ('measured','issued')}
    return records,updates,startup,receipts,process_time()-t


def stats(rows,held):
    checks = rows+held
    windows = {r['seed']:r['recovery']['blade']['windows'] for r in checks}
    tip = {k:max(w['path'] for w in v) for k,v in windows.items()}
    return dict(all=full.summary(rows),first=full.summary([r for r in rows if not r['offer']]),
                later=full.summary([r for r in rows if r['offer']]),
                flags=[k for k,v in windows.items() if v[0]['flag']],
                sustained=[k for k,v in windows.items() if any(w['flag'] for w in v)],
                peak=max(tip.values()),first_peaks=[tip[r['seed']] for r in rows if not r['offer']])


def main():
    start = process_time()
    old = desk.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),Path(before.__file__),Path(quiet.__file__),Path(matched.__file__),
             ROOT/'PROTOCOL.md',old,*[run.path(i) for i in range(4)],*map(Path,json.loads(old.read_text())['pins'])}
    tasks = [(g,flag) for flag in (False,True) for g in range(4)]
    groups,waits,starts,updates,traces,holds,cpu = {},{},{},{},{},[],0.
    with ProcessPoolExecutor(4) as pool:
        for (g,centered),(records,writes,header,labels,elapsed) in zip(tasks,pool.map(verify,tasks),strict=True):
            branch = run if centered else desk
            tag = 'center' if centered else 'old'
            starts.setdefault(tag,[]).append(header)
            updates.setdefault(tag,[]).append(writes)
            cpu += elapsed
            for k,r,h in records:
                role = tag+'_'+k
                r['role'] = role
                if h is None:
                    assert not r['allowed'] and not r['wrote']
                    waits.setdefault(role,[]).append(r)
                else:
                    assert r['write'] is None or r['write']>=0
                    groups.setdefault(role,[]).append(dict(r,receipt=labels[k,r['seed']]))
                    holds.append(dict(h,role=role))
            for r in sim.play.read(branch.path(g)):
                traces[tag+'_'+r['role'],r['seed']] = r
            print(tag,g,flush=True)
    scores = {k:stats(v,waits[k]) for k,v in groups.items()}
    contrasts = {a+'_'+b:matched.contrast(a,b,groups,traces,waits) for a,b in
                 [('center_carry','old_carry'),('center_static','old_static'),
                  ('center_carry','center_static'),('old_carry','old_static')]}
    warm = {k:base.paired.totals([r['motion']['measured'] for r in v]) for k,v in starts.items()}
    a,b = 'center_carry','old_carry'
    change = contrasts[a+'_'+b]
    v,w = scores[a],scores[b]
    tests = dict(quieter=len(v['flags'])<len(w['flags']) and not change['flags'],
                 sustained=not set(v['sustained']).difference(w['sustained']),
                 starts=not change['new_misses'],
                 retention=not any(change['changes'][m]['losses'] for m in ('second','pair')),
                 motion=all(change['motion'][a][k]<=1.1*change['motion'][b][k] for k in ('jerk','fast')))
    d = dict(starts=starts,updates=updates,statistics=scores,contrasts=contrasts,startup=warm,
             checks=tests,passed=all(tests.values()))
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    print(d['cpu'],tests)
    for k,v in scores.items():
        print(k,v['flags'],v['sustained'],v['all'])


if __name__=='__main__':
    main()
