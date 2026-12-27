"""CL1709. Check changing-mechanics runs and reconstruct all public decisions."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import plant_switch as sim, ready_position_trial_score as check
from .plant_switch import ROOT,MODES,roster,src,gap
from .ready_position_trial_score import read,stop,audit,repeat,baseline,validate,past,old,count,job


def verify(rows,mode):
    # The offline import profile and live observer both receive the table prior.
    # Only the active observer is responsible for within-motion changes.
    factory = job.law.Session
    def make(_):
        return factory('fixed' if mode=='fixed' else 'instant')
    prior = sim.run.start(1)[0,:24]
    with (patch.object(job.law,'Session',make),
          patch.object(sim.prev,'estimate',lambda *_:prior),
          patch.object(sim.prev,'learned',lambda:None)):
        if mode in ('fixed','reset'):
            # Their offline profile is frozen too. Check each initialization.
            checks = [check.verify([r|{'offer':0}],'prior') for r in rows]
            return {k:sum(v[k] for v in checks) for k in ('decisions','changes','updates')}
        return check.verify(rows,'prior')


def replay_script(g):
    return audit.REPLAY.replace("require('./scripts/continual/elbow_actuator.cjs').install();",
           "require('./scripts/continual/plant_switch.cjs').install("+json.dumps(sim.curves(g))+");")


def certify(g,mode,rows,rec,clock,driver=sim):
    assert src.pins(list(map(Path,rec['pins'])))==rec['pins']
    assert rec['curves']==sim.curves(g)
    with sim.config(),sim.active.config(),roster.config():
        for r,frames,ref in zip(rows,rec['receipts'],clock,strict=True):
            old.check_age(frames,ref,sim.AGE[g])
            assert r['angle']==sim.ANGLES[g][0]
            stop.timing.verify(r,frames,gap.clock(g))
            if r['offer']==8:
                assert not any(t['started'] for t in r['trace'])
            assert tuple(map(len,(r['warm'],r['idle'],r['prefix']['prep'],r['trace'])))==(
                int(r['offer']==0),10,60,75)
        proof = dict(removed=baseline.masks(rows,rec['log'],g))
    proof.update(reissued=repeat.replay(rows,g,mode,driver.condition))
    with patch.object(audit,'REPLAY',replay_script(g)):
        proof.update(actuator=audit.receipts(rows,roster.alternate(g)))
        ends = stop.settle(rows,roster.alternate(g))
    return proof,ends


def compare(g,batch,ends):
    checks = []
    for i,r in enumerate(batch['prior']):
        arms = {k:v[i] for k,v in batch.items()}
        common = set.intersection(*(audit.interval(b) for b in arms.values()))
        item = dict(seed=r['seed'],level=r['level'],offer=r['offer'],group=g,common=len(common),
                    slow=(g//2==int(i in (2,3))),kind=roster.style(g,r['offer']),events={})
        for k,a in arms.items():
            assert all(a[n]==r[n] for n in ('level','seed','angle','release_z','offer','sign'))
            item['events'][k] = validate(a,True)
            m = baseline.grade(a,common,ends[k][i])
            full = audit.interval(a)
            assert m['hits']==count(a,45)
            m.update(high=count(a,50),full_motion=audit.movement(a,full),active_length=len(full),
                     expiry=next((t['i'] for t in a['trace'] if t['stopped']),None),
                     impacts=a['contacts'][:4],diff=check.difference(r,a,i==0))
            assert not m['excess'] and (not m['end'] or m['end']['pitch']<=4)
            item[k] = m
        if i==0 and 'reset' in arms:
            assert item['reset']['diff'] is None
        item['base'] = item['prior']
        checks.append(item)
    return checks


def block(g):
    files = [Path(m.__file__) for m in (sim,check,old,past,past.study,past.values,past.study.motor,baseline,
                past.carrier,repeat,stop,audit,past.job.law,past.run)]
    timing = roster.ROOT/f'cost-flex-{g}.json'
    clock = json.loads(timing.read_bytes())['receipts']
    files.extend([Path(__file__),timing,Path(roster.__file__),Path(count.__code__.co_filename)])
    proof,batch,ends = {},{},{}
    cost = 0.
    for mode in MODES:
        f,p = ROOT/f'cost-{mode}-{g}.json',sim.path(g,mode)
        files.extend((f,p))
        rec = json.loads(f.read_bytes())
        cost += rec['cpu']
        batch[mode] = rows = read(p)
        proof[mode] = verify(rows,mode)
        stats,ends[mode] = certify(g,mode,rows,rec,clock)
        proof[mode].update(stats)
    checks = compare(g,batch,ends)
    print('verified',g,proof,flush=True)
    with (ROOT/f'check-{g}.json').open('x') as f:
        json.dump(dict(rows=checks,proof=proof,cpu=cost+past.job.base.cpu(),pins=src.pins(files)),f,allow_nan=False)
        f.write('\n')


def report(rows,modes):
    # A very short activation can end before any measurable motion.
    # Omit it only from speed/jerk comparisons, equally across conditions.
    def eligible(r):
        return all(r[k]['motion'] and all(r[k]['motion'][a]['jerk_per_speed'] is not None
                   for a in ('issued','measured')) for k in modes)
    paired = [r if eligible(r) else r|{k:r[k]|{'motion':None} for k in modes} for r in rows]
    stats = {k:baseline.prior.summary(paired,k) for k in modes}
    for k in modes:
        stats[k]['motion']['excluded'] = [r['seed'] for r in rows if r['level'] and not eligible(r)]
        for axis in ('measured','issued'):
            stats[k]['motion'][axis]['fast'] = sum(r[k]['motion'][axis]['fast'] for r in rows
                                                  if r[k]['motion'])
    for k,s in stats.items():
        for name,field in [('main','hits'),('high','high')]:
            pairs = [r for r in rows if r['level'] is not None]
            s[name] = dict(total=sum(r[k][field] for r in pairs),
                phases=[sum(r[k][field] for r in pairs if r['offer']//2==i) for i in range(3)],
                by_response=[sum(r[k][field] for r in pairs if r['slow']==v) for v in (False,True)],
                by_level=[sum(r[k][field] for r in pairs if r['level']==v) for v in (.62,.78)],
                groups=[sum(r[k][field] for r in pairs if r['group']==g) for g in range(4)],
                offers=[sum(r[k][field] for r in pairs if r['offer']==j) for j in range(6)])
        print(k,s['main'],s['high']['total'],s['reached'],s['full_turns'])
    return stats


def finalize():
    files = [ROOT/f'check-{g}.json' for g in range(4)]
    data = [json.loads(f.read_bytes()) for f in files]
    rows = [r for d in data for r in d['rows']]
    assert len({r['seed'] for r in rows})==len(rows)==28
    stats = report(rows,MODES)
    contrasts = {k:baseline.contrast(rows,'prior',k) for k in MODES if k!='prior'}
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(stats=stats,contrasts=contrasts,cpu=sum(d['cpu'] for d in data)+past.job.base.cpu(),
                  pins=src.pins([*files,Path(__file__)])),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    if len(sys.argv)>1:
        block(int(sys.argv[1]))
    else:
        finalize()
