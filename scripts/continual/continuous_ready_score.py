"""CL997. Rebuild prior physical history, return receipts, observations and play."""
from concurrent.futures import ProcessPoolExecutor
import json
from math import atan2,degrees,floor
from pathlib import Path
from statistics import mean,median
import subprocess
from time import process_time
from unittest.mock import patch

import numpy as np

from . import continuous_ready as run, roll_gap_score as roll, paired_turns as paired
from .continuous_ready import ROOT,ROLES,SCRIPT,sim,job,trial,source
from .roll_gap_score import score,full,load

audit = score.audit.prior.audit
STEP = 360/4096


def check_return(r,parent):
    prep = r['prefix']['prep']
    origin = r['prefix']['origin']
    tag = max(-11,min(11,floor(-r['estimate']/(3*STEP)+.5)))
    assert origin==[0.,*([tag*STEP]*3),0.] and len(prep)==30
    previous = np.array(parent['trace'][-1]['issued'])
    for t in prep:
        q = np.array(t['encoder'])
        np.testing.assert_allclose(q,np.rint(np.array(t['measured'])/STEP)*STEP,atol=1.e-10,rtol=0.)
        remaining = origin-previous
        extent = max(abs(remaining))
        if extent:
            lead = np.sign(remaining)*(previous-q)>=6*STEP
            rate = np.where(lead | (extent<=4*STEP),1.,2.)
            previous += STEP*np.floor(remaining*rate/extent+.5)
        assert previous.tolist()==t['issued']
    assert previous.tolist()==origin
    u = np.array([t['issued'] for t in [parent['trace'][-1],*prep,*r['trace']]])
    changes = abs(np.diff(u,axis=0))
    assert abs(u).max()<=3 and changes.max()<=8*STEP and changes[:30].max()<=2*STEP
    assert not changes[30].any()
    block = [*prep,r['trace'][0]]
    return dict(measured=paired.measure(block,'measured'),issued=paired.measure(block,'issued'),
                arrival=max(abs(x-y) for x,y in zip(block[-1]['measured'],origin)))


def blade(world):
    times = np.asarray(world.times)
    sel = times[(times>=-.5-1e-10)&(times<=-.4+1e-10)]
    assert abs(sel[-1]-sel[0]-.1)<1e-10
    centers = [world.rig.face(world.sample(t)) for t in sel]
    segment = np.linalg.norm(np.diff(centers,axis=0),axis=1)
    path = float(1000*segment.sum())
    speed = max(segment/np.diff(sel))
    normal = world.sample(-.5).rotation[:,2]
    return dict(path=path,speed=float(speed),flag=bool(path>1 or speed>.05),
                tilt=degrees(atan2(normal[1],normal[2])))


def verify(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    rows = iter(sim.play.read(run.path(g)))
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    mech = 'alternate' if job.run.alternate(g) else 'original'
    records = []
    with (patch.object(job,'STATE',trial.prior.STATE),patch.object(sim.motor.long_offer,'LAST',59),
          patch.object(score.timing.face_response,'packets',lambda r:score.timing.packets(r,cost)),
          sim.play.engine(SCRIPT) as engine,
          subprocess.Popen(['node',str(score.audit.PLANT),mech],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                           text=True) as actuator):
        for parent,key,level,place,wrist,offset in run.cases(g):
            batch = {k:next(rows) for k in ROLES}
            blocks = {k:paired.extract(r) for k,r in batch.items()}
            with run.view(g,key,place,wrist,offset):
                for k,r in batch.items():
                    assert all(r[a]==v for a,v in key.items())
                    assert (r['role'],r['previous'],r['level'],r['angle'],r['offer'])==(
                        k,parent['seed'],level,parent['angle'],parent['offer'])
                    label = parent['lesson']['adjusted']
                    learned = parent['estimate'] if label is None else label-sum(parent['prefix']['prep'][-1]['issued'])
                    estimate = dict(keep=parent['estimate'],level=0.,learn=learned)[k]
                    assert r['estimate']==estimate
                    act,origin,replay,ret = run.start(engine,g,parent,key,estimate)
                    prefix = r['prefix']
                    assert prefix['origin']==origin and prefix['prep']==[
                        {a:b for a,b in t.items() if a!='steps'} for t in ret]
                    assert ret[0]['measured']==batch['learn']['prefix']['prep'][0]['measured']
                    ret_metrics = check_return(r,parent)
                    view = dict(r,trace=[audit.relative(t,origin) for t in r['trace']])
                    def tick(header,sample):
                        return audit.relative(act(None,sample),origin)
                    score.timing.timing(r,cost)
                    with run.continued(parent,level,replay,ret) as (_,worlds):
                        audit.audit.verify(view,tick)
                        world, = worlds
                        ret_metrics['blade'] = blade(world)
                    info = dict(seed=r['seed'],previous=r['previous'],recovery=ret_metrics,estimate=estimate)
                    if level is None:
                        m = dict(info,allowed=any(t['started'] or t['obs']['allowed'] for t in view['trace']),
                                 wrote=any(any(t['issued']) for t in view['trace']))
                        records.append((k,m,None))
                        continue
                    m = score.audit.full.measure(view,info,g)
                    m['windows'] = {}
                    for u in ROLES[1:]:
                        n = min(len(blocks['learn']),len(blocks[u]))
                        if k in ('learn',u) and n:
                            m['windows'][u] = {f:paired.measure(blocks[k][:n],f) for f in ('measured','issued')}
                    # Replay the full command train. Only the second stop is scored.
                    past = [dict(issued=t['issued'],measured=t['measured']) for t in
                            parent['prefix']['prep']+parent['trace']]
                    h = score.audit.hold.audit(dict(r,prefix=dict(prep=past+prefix['prep'])),actuator)
                    records.append((k,m,h))
    assert actuator.returncode==0 and next(rows,None) is None
    return records,process_time()-start


def grade(groups,waits,holds,before):
    scores = {}
    for name,test in [('all',lambda r:True),('weak',lambda r:r['level']==.74),('strong',lambda r:r['level']==.83),
                      ('zero',lambda r:before[str(r['previous'])]==0),('one',lambda r:before[str(r['previous'])]==1)]:
        scores[name] = {k:full.summary(list(filter(test,v))) for k,v in groups.items() if any(map(test,v))}
    prep = {}
    for k,v in groups.items():
        ret = [r['recovery'] for r in v]
        prep[k] = dict(tilt=mean(abs(r['blade']['tilt']) for r in ret),
                       travel=median(r['measured']['path'] for r in ret),peak=max(r['arrival'] for r in ret),
                       flags=[r['seed'] for r in v if r['recovery']['blade']['flag']],
                       path=max(r['blade']['path'] for r in ret),speed=max(r['blade']['speed'] for r in ret))
    changes,checks = {},{}
    for u in ROLES[1:]:
        a,b = groups['learn'],groups[u]
        d = full.compare(a,b,full.strongest(a+b))
        motion = {m:{k:paired.totals([r['windows'][u][m] for r in groups[k] if u in r['windows']])
                     for k in ('learn',u)} for m in ('measured','issued')}
        x,y = motion['measured'].values()
        assert x['seconds']==y['seconds']
        misses = [r['seed'] for r,s in zip(a,b,strict=True) if r['gate'] is None and s['gate'] is not None]
        changes[u] = dict(diff=d,motion=motion,new_misses=misses)
        checks[u] = dict(pairs=d['pair']['net']>=3 and d['pair']['drop_best_group']>0,
                         fourth=d['triple']['net']>=0,hits=d['active']['drop_best']>0,
                         permission=not misses and not any(r['write'] is not None and r['write']<0 for r in a+b)
                         and not any(r['allowed'] or r['wrote'] for r in waits['learn']+waits[u]),
                         motion=all(x[m]<=1.1*y[m] for m in ('jerk','turns')))
    return dict(scores=scores,prep=prep,changes=changes,checks=checks,
                settle=score.audit.comparison.paired_holds(holds,groups))


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',job.pair.host.CAL,trial.prior.STATE,run.PRIOR,score.audit.PLANT,
             *[run.path(g) for g in range(4)],*[Path(m.__file__) for m in (run,source,paired,score,full,audit,trial)],
             *[Path(f'scripts/continual/{s}.cjs') for s in (SCRIPT,'return_motion','body_diversity','roll_feedback')]}
    old = load(source.ROOT/'results.json',files)
    before = {str(r['seed']):sum(r['active']) for r in old['groups']['filter'] if r['offer'] in (2,4,6,8)}
    groups,waits = ({k:[] for k in ROLES} for _ in range(2))
    holds,cpu = [],0.
    with ProcessPoolExecutor(4) as pool:
        for records,elapsed in pool.map(verify,range(4)):
            cpu += elapsed
            for k,m,h in records:
                if h is None:
                    waits[k].append(m)
                else:
                    groups[k].append(m)
                    holds.append(h)
    assert all(len(v)==12 for v in groups.values()) and all(len(v)==4 for v in waits.values())
    assert {str(r['previous']) for r in groups['learn']}=={s for s,n in before.items() if n<=1}
    result = grade(groups,waits,holds,before)
    result.update(groups=groups,waits=waits,holds=holds,before=before,cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['checks'],result['prep'],result['cpu'])
    for name,v in result['scores'].items():
        print(name,[(k,r['n'],r['pair'],r['triple'],r['all_active'],r['misses']) for k,r in v.items()])


if __name__=='__main__':
    main()
