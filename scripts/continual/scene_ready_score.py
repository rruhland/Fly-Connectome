"""CL807. Rebuild the memory in order and replay every command and collision."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from statistics import median
from time import process_time
from unittest.mock import patch

from . import scene_ready as run

learner,sim,study,ready=run.learner,run.sim,run.study,run.ready
audit=learner.audit


def verify(r,key,memory,engine):
    angles,current=learner.observe(key,r['angle'],r['level'])
    assert angles==r['angles'] and learner.digest(memory)==r['before_hash']
    predictions,best=learner.recall(memory,current,angles)
    estimate=predictions[r['role']]
    assert r['estimate']==estimate and best==r['best']
    # CL802's fixed two-moment lookup is the only replaced part of the
    # verifier. Replay the exact preparation, packets, control and physics.
    shim=dict(r,memory=[0.,0.],after=[0.,0.],role='reset')
    with patch.object(ready.old.Vertical,'read',lambda self,visual:estimate):
        view,prep=audit.validate(shim,key,engine,shim['memory'])
    after=learner.learn(memory,current,r['trace'])
    assert r['after_hash']==learner.digest(after)
    prep.update(lessons=len(memory),added=len(after)-len(memory),matched=best is not None,
                memory_bytes=len(json.dumps(after,allow_nan=False)))
    return dict(view,role=r['role']),prep,json.loads(json.dumps(after,allow_nan=False))


def load(g):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    a=json.loads((study.ROOT/'results.json').read_text())
    hashes={}
    p=study.path(g)
    assert sha256(p.read_bytes()).hexdigest()==a['hashes'][str(p)]
    baseline=sim.play.read(p)
    groups={'reset':[r for r in a['groups'] if r['group']==g]}
    waits={'reset':[a['waits'][g]]}
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(ready.SCRIPT) as engine:
        for k in run.ROLES:
            p=run.path(k,g)
            hashes[str(p)]=sha256(p.read_bytes()).hexdigest()
            memory,groups[k],waits[k]=[],[],[]
            for r,b,(key,level,angle,j,camera,room) in zip(sim.play.read(p),baseline,study.cases(g),strict=True):
                assert all(r[field]==v for field,v in key.items()) and r['role']==k
                assert (r['level'],r['angle'],r['offer'])==(level,angle,j)
                with study.view(camera,room):
                    view,prep,memory=verify(r,key,memory,engine)
                if r['estimate'] is None:
                    assert r['trace']==b['trace'] and r['contacts']==b['contacts']
                if level is None:
                    assert prep['added']==0
                    waits[k].append(dict(seed=r['seed'],allowed=any(t['started'] for t in view['trace']),
                                         wrote=any(any(t['issued']) for t in view['trace']),**prep))
                else:
                    groups[k].append(dict(audit.panel_score.metrics(view),group=g,offer=j,**prep))
    return groups,waits,hashes,process_time()-start


def subset(groups,predicate):
    rows={k:[r for r in rs if predicate(r)] for k,rs in groups.items()}
    scores={k:audit.summary(rs) for k,rs in rows.items()}
    for k,s in scores.items():
        s.update(combined_path=median(r['prep_path']+r['actual']['path_deg'] for r in rows[k]),
                 max_bytes=max(r.get('memory_bytes',0) for r in rows[k]))
    effects={k:audit.comparison(rows['bank'],rs) for k,rs in rows.items() if k!='bank'}
    return dict(scores=scores,effects=effects)


def grade(groups,waits):
    later=subset(groups,lambda r:r['offer'] not in (0,4))
    full=subset(groups,lambda r:True)
    novel=subset(groups,lambda r:r['offer'] in (0,4))
    back=subset(groups,lambda r:r['offer']==7)
    e=later['effects']
    d=e['reset']
    success=(d['net']>=5 and d['net']>max(d['pair_group']) and d['triple']>=3
             and min(d['pair_angle'][::2])>0 and d['level_lost']<=1
             and not full['effects']['reset']['new_misses'] and not full['scores']['bank']['early']
             and not any(r['allowed'] or r['wrote'] for r in waits['bank']))
    multiple=(success and back['effects']['latest']['net']>0 and
              all(e[k]['net']>=2 and e[k]['triple']>=1 and e[k]['net']>max(e[k]['pair_group'])
                  for k in ('latest','first')))
    return dict(full=full,later=later,novel=novel,back=back,success=success,multiple=multiple)


def main():
    groups={k:[] for k in ('reset',*run.ROLES)}
    waits={k:[] for k in groups}
    hashes=json.loads((study.ROOT/'results.json').read_text())['hashes']
    cpu=0.
    with ProcessPoolExecutor(4) as pool:
        for g,w,h,cost in pool.map(load,range(4)):
            for k in groups:
                groups[k].extend(g[k])
                waits[k].extend(w[k])
            hashes.update(h)
            cpu+=cost
    d=dict(grade(groups,waits),groups=groups,waits=waits,hashes=hashes)
    (run.ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
    for k,s in d['later']['scores'].items():
        print(k,s['active'],s['pair'],s['triple'],s['all_active'],s['angle_mae'],s['misses'],s['ends'])
    print('Behavior',d['success'],'Multiple',d['multiple'],'CPU',cpu)


if __name__=='__main__':
    main()
