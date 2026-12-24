"""CL817. Verify public frame ordering and every mechanical intervention."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from time import process_time
from unittest.mock import patch
from . import second_drop_score as audit, tool_update as study

base,sim=study.base,study.sim
scoring=audit.audit


def group(g,run=study):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    p=run.path(g)
    b=base.path(g)
    prior=json.loads((base.ROOT/'results.json').read_text())
    assert sha256(b.read_bytes()).hexdigest()==prior['hashes'][str(b)]
    refs=[r for r in sim.play.read(b) if r['role']=='carry']
    rows=iter(sim.play.read(p))
    groups={k:[] for k in run.ROLES}
    waits={k:[] for k in groups}
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(run.SCRIPT) as engine:
        for a,(parent,key,level,angle,j,camera,room) in zip(refs,base.cases(g),strict=True):
            with base.scenes.view(camera,room):
                for role in run.ROLES:
                    r=next(rows)
                    assert all(r[k]==v for k,v in key.items())
                    assert (r['previous'],r['level'],r['angle'],r['offer'],r['role'])==(
                        parent['seed'],level,angle,j,role)
                    assert r['recovery']==a['recovery']
                    view=audit.verify(parent,r,level,role,study.attach(engine,parent))
                    if level is None:
                        waits[role].append(dict(seed=r['seed'],allowed=any(t['started'] for t in view['trace']),
                                                wrote=any(any(t['issued']) for t in view['trace'])))
                        continue
                    changed=next((u['i'] for u,t in zip(r['trace'],a['trace'],strict=True)
                                  if u['issued']!=t['issued']),None)
                    extra=run.check(r,a) if hasattr(run,'check') else {}
                    groups[role].append(dict(scoring.panel_score.metrics(view),group=g,offer=j,
                                         previous=parent['seed'],first_change=changed,**extra))
    assert next(rows,None) is None
    return groups,waits,{str(p):sha256(p.read_bytes()).hexdigest()},process_time()-start


def contrasts(groups,method):
    effects={}
    for k,rs in groups.items():
        if k==method:
            continue
        e=scoring.comparison(groups[method],rs)
        e['seconds_lost']=sum(r['lost_second'] for r in e['records'])
        effects[k]=e
    return effects


def grade(groups,waits):
    scores={k:scoring.panel_score.summary(g) for k,g in groups.items()}
    effects=contrasts(groups,'update')
    a=effects['carry']
    behavior=(a['net']>=3 and a['triple']>=2 and a['net']>max(a['pair_group']) and a['seconds_lost']<=1
              and all(effects[k]['net']>=2 and effects[k]['triple']>0 for k in ('reset','shift'))
              and all(effects[k]['pair_losses']<=2 and not effects[k]['new_misses']
                      for k in ('reset','shift','carry')) and not scores['update']['early']
              and not any(r['allowed'] or r['wrote'] for r in waits['update']))
    motion=scoring.audit.movement(scores['update'],scores['carry'])
    return dict(scores=scores,effects=effects,behavior=behavior,motion=motion)


def report(run,worker,judge,prior=None):
    if prior is None:
        prior=json.loads((base.ROOT/'results.json').read_text())
    groups,waits,hashes=prior['groups'],prior['waits'],prior['hashes']
    for k in run.ROLES:
        groups[k]=[]
        waits[k]=[]
    cpu=0.
    with ProcessPoolExecutor(3) as pool:
        for g,w,h,c in pool.map(worker,range(4)):
            for k in run.ROLES:
                groups[k].extend(g[k])
                waits[k].extend(w[k])
            hashes.update(h)
            cpu+=c
    assert all(len(g)==24 for g in groups.values()) and all(len(g)==4 for g in waits.values())
    d=dict(judge(groups,waits),groups=groups,waits=waits,hashes=hashes)
    (run.ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
    for k,s in d['scores'].items():
        print(k,s['active'],s['pair'],s['triple'],s['all_active'],s['misses'],s['terminal_ready'])
    print(d['behavior'],d['motion'],'CPU',cpu)


if __name__=='__main__':
    report(study,group,grade)
