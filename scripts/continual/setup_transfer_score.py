"""CL1124. Cross both calibration and memory conditions on identical offers."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
from time import process_time
from unittest.mock import patch

from . import setup_transfer as run, centered_setup_score as audit
from .centered_setup_score import base,matched,stats,sim,full
from .setup_transfer import ROOT,Panel,ROLES


def verify(task):
    with patch.multiple(audit,run=Panel(True),desk=Panel(False)):
        return audit.verify(task)


def calibration(g,header,first):
    (key,*_),place,wrist,offset = next(run.offers(g))
    with Panel(False).setup(),run.play.view(g,key,place,wrist,offset):
        _,sensor = run.play.sim.motor.prior.rig_for(key['mode'],True)
    return dict(external_ms=1000*sensor.age,wrist_ms=run.AGES[g],mount_deg=run.ANGLES[g],
                error_ms=header['external']-1000*sensor.age,wrist_error_ms=header['wrist']-run.AGES[g],
                mount_error_deg=first['estimate']-run.ANGLES[g])


def compare_online(a,b,groups,traces,waits):
    for x,y in zip(groups[a],groups[b],strict=True):
        if not x['offer']:
            assert traces[a,x['seed']]['trace']==traces[b,y['seed']]['trace']
    result = matched.contrast(a,b,groups,traces,waits)
    change = result['changes']
    result['learning'] = change['active']['drop_best_group']>0 and not change['pair']['losses']
    return result


def decision(scores,comparison,warm):
    a,b = 'center_carry','old_carry'
    active,old = scores[a],scores[b]
    tests = dict(quiet=len(active['first_flags'])<len(old['first_flags']),
                 sustained=not set(active['sustained']).difference(old['sustained']),
                 first=active['first']['second']>old['first']['second'],
                 starts=not comparison['new_misses'],
                 retention=not any(comparison['changes'][k]['losses'] for k in ('second','pair')),
                 startup=all(warm['center'][k]<=1.1*warm['old'][k] for k in ('jerk','fast')),
                 motion=all(comparison['motion'][a][k]<=1.1*comparison['motion'][b][k] for k in ('jerk','fast')))
    return tests


def main():
    start = process_time()
    original = audit.ROOT/'results.json'
    tasks = [(g,flag) for flag in (False,True) for g in range(4)]
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',original,
             *[Panel(flag).path(g) for g,flag in tasks],*map(Path,json.loads(original.read_text())['pins'])}
    groups,waits,starts,updates,traces,holds,cpu = {},{},{},{},{},[],0.
    with ProcessPoolExecutor(4) as pool:
        for (g,centered),(records,writes,header,labels,elapsed) in zip(tasks,pool.map(verify,tasks),strict=True):
            tag = 'center' if centered else 'old'
            rows = sim.play.read(Panel(centered).path(g))
            header['calibration'] = calibration(g,header,rows[0])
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
            for r in rows:
                traces[tag+'_'+r['role'],r['seed']] = r
            print(tag,g,flush=True)
    scores = {k:dict(stats(v,waits[k]),cells=[full.summary([r for r in v if r['group']==g])
                                              for g in range(4)]) for k,v in groups.items()}
    for k,rows in groups.items():
        scores[k]['first_flags'] = [r['seed'] for r in rows if not r['offer']
                                    and r['seed'] in scores[k]['sustained']]
    contrasts = {role:matched.contrast('center_'+role,'old_'+role,groups,traces,waits) for role in ROLES}
    learned = {tag:compare_online(tag+'_carry',tag+'_static',groups,traces,waits) for tag in starts}
    warm = {k:base.paired.totals([r['motion']['measured'] for r in v]) for k,v in starts.items()}
    errors = {k:{f:mean(abs(r['calibration'][f]) for r in v)
                 for f in ('error_ms','wrist_error_ms','mount_error_deg')} for k,v in starts.items()}
    tests = decision(scores,contrasts['carry'],warm)
    d = dict(starts=starts,updates=updates,statistics=scores,contrasts=contrasts,startup=warm,
             errors=errors,learned=learned,checks=tests,passed=all(tests.values()))
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    print(d['cpu'],tests)
    for k,v in scores.items():
        print(k,v['sustained'],v['all'])


if __name__=='__main__':
    main()
