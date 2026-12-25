"""CL1005. Replay the entire cold start from the empty prior pose."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
import subprocess
from time import process_time
from unittest.mock import patch

import numpy as np

from . import motion_start as run, continuous_ready_score as prior
from .motion_start import ROOT,ROLES,play,sim,job,trial,fit
from .continuous_ready_score import paired,score,full,load,audit,STEP


def verify(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    training = load(fit.earlier.ROOT/'results.json',set())['rows']
    model = fit.train((r['views'],r['q']) for r in training)
    assert model==load(fit.ROOT/'results.json',set())['model']
    rows = iter(sim.play.read(run.path(g)))
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    mech = 'alternate' if job.run.alternate(g) else 'original'
    records = []
    with (patch.object(job,'STATE',trial.prior.STATE),patch.object(sim.motor.long_offer,'LAST',59),
          patch.object(score.timing.face_response,'packets',lambda r:score.timing.packets(r,cost)),
          sim.play.engine(play.SCRIPT) as engine,
          subprocess.Popen(['node',str(score.audit.PLANT),mech],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                           text=True) as actuator):
        for item in run.offers(g):
            key,level,angle,j = item[0]
            batch = {k:next(rows) for k in ROLES}
            blocks = {k:paired.extract(r) for k,r in batch.items()}
            for k,r in batch.items():
                assert (r['role'],r['level'],r['angle'],r['offer'])==(k,level,angle,j)
                assert all(r[a]==v for a,v in key.items())
                if k!='opposite':
                    assert all(r[m]==batch['learn'][m] for m in ('warm','idle','x'))
                score.timing.timing(r,cost)
                with run.episode(engine,g,item,k,model) as (initial,act,worlds):
                    assert all(r[a]==v for a,v in initial.items())
                    assert r['estimate']==r['cue']['estimate']
                    for t in r['warm']+r['idle']:
                        np.testing.assert_allclose(t['encoder'],STEP*np.rint(np.array(t['measured'])/STEP),atol=1e-10)
                    assert all(t['issued']==r['warm'][-1]['issued'] for t in r['idle'])
                    recovery = prior.check_return(r,dict(trace=r['idle']))
                    origin = r['prefix']['origin']
                    view = dict(r,trace=[audit.relative(t,origin) for t in r['trace']])
                    def tick(header,sample):
                        return audit.relative(act(None,sample),origin)
                    audit.audit.verify(view,tick)
                    w, = worlds
                    assert w.times[-1]==2.
                    recovery['blade'] = prior.blade(w)
                info = dict(seed=key['seed'],recovery=recovery,estimate=r['estimate'],
                            missing=min(map(len,r['x']))<3,warm=paired.measure(r['warm'],'measured'))
                if level is None:
                    m = dict(info,allowed=any(t['started'] or t['obs']['allowed'] for t in view['trace']),
                             wrote=any(any(t['issued']) for t in view['trace']))
                    records.append((k,m,None))
                    continue
                m = score.audit.full.measure(view,info,g)
                m['windows'] = {}
                for u in ROLES[1:]:
                    n = min(len(blocks['learn']),len(blocks[u]))
                    if n and k in ('learn',u):
                        m['windows'][u] = {f:paired.measure(blocks[k][:n],f) for f in ('measured','issued')}
                commands = r['warm']+r['idle']+r['prefix']['prep']
                h = score.audit.hold.audit(dict(r,prefix=dict(prep=commands)),actuator)
                records.append((k,m,h))
    assert actuator.returncode==0 and next(rows,None) is None
    return records,process_time()-start


def grade(groups,waits,holds):
    scores = {}
    for label,level in [('all',None),('weak',.74),('strong',.83)]:
        scores[label] = {k:full.summary([r for r in v if level is None or r['level']==level])
                         for k,v in groups.items()}
    prep = {}
    for k,v in groups.items():
        all_rows = v+waits[k]
        prep[k] = dict(tilt=mean(abs(r['recovery']['blade']['tilt']) for r in v),
                       error=mean(abs(r['angle']-r['estimate']) for r in v),
                       flags=[r['seed'] for r in all_rows if r['recovery']['blade']['flag']],
                       peak=max(r['recovery']['blade']['path'] for r in all_rows),
                       missing=sum(r['missing'] for r in all_rows),
                       early=[r['seed'] for r in v if r['write'] is not None and r['write']<0],
                       held=[r['seed'] for r in waits[k] if r['allowed'] or r['wrote']],
                       warm=paired.totals([r['warm'] for r in all_rows]))
    changes,checks = {},{}
    for u in ROLES[1:]:
        a,b = groups['learn'],groups[u]
        d = full.compare(a,b,full.strongest(a+b))
        motion = {f:{k:paired.totals([r['windows'][u][f] for r in groups[k] if u in r['windows']])
                     for k in ('learn',u)} for f in ('measured','issued')}
        x,y = motion['measured'].values()
        assert x['seconds']==y['seconds']
        misses = [r['seed'] for r,s in zip(a,b,strict=True) if r['gate'] is None and s['gate'] is not None]
        changes[u] = dict(diff=d,motion=motion,new_misses=misses)
        checks[u] = dict(pairs=d['pair']['net']>=3,omit=d['pair']['drop_best_group']>0,
                         fourth=d['triple']['net']>=0,hits=d['active']['drop_best']>0,
                         permission=not misses and all(not prep[k][f] for k in ('learn',u) for f in ('early','held')),
                         motion=all(x[m]<=1.1*y[m] for m in ('jerk','turns')))
    return dict(scores=scores,prep=prep,changes=changes,checks=checks,
                settle=score.audit.comparison.paired_holds(holds,groups))


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',run.SCRIPT,*[run.path(g) for g in range(4)],
             *[Path(m.__file__) for m in (run,prior,play,fit,score,full,paired,audit,trial)]}
    for parent in (fit,play):
        old = load(parent.ROOT/'results.json',files)
        files.update(map(Path,old['pins']))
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
    result = grade(groups,waits,holds)
    result.update(groups=groups,waits=waits,holds=holds,cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['checks'],result['cpu'])
    for name,v in result['scores'].items():
        print(name,[(k,r['pair'],r['triple'],r['all_active'],r['misses']) for k,r in v.items()])


if __name__=='__main__':
    main()
