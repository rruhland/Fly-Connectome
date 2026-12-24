"""CL814. Rebuild the first attempt and replay the ongoing plant across Ready."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from time import process_time
from unittest.mock import patch
import numpy as np
from . import second_drop as study, learned_ready_score as audit

sim=study.sim


def verify(parent,r,level,role,engine):
    assert r['origin']==parent['prefix']['origin']
    origin=np.array(r['origin'])
    with study.continuation(parent,level,role,engine) as recovery:
        assert recovery==r['recovery']
        view=dict(r,trace=[audit.relative(t,origin) for t in r['trace']])
        def tick(header,sample):
            return audit.relative(engine(None,dict(obs=sample)),origin)
        audit.audit.verify(view,tick)
    commands=np.array([t['issued'] for t in recovery+r['trace']])
    change=np.diff(commands,axis=0,prepend=[parent['trace'][-1]['issued']])
    assert abs(change).max()<=8*audit.TICK and abs(change[:30]).max()<=2*audit.TICK
    assert abs(commands).max()<=3 and not change[30].any()
    assert abs(np.array(r['trace'][0]['measured'])-origin).max()<.35
    return view


def group(g):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    groups={k:[] for k in study.ROLES}
    waits={k:[] for k in groups}
    path=study.path(g)
    rows=iter(sim.play.read(path))
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(study.SCRIPT) as engine:
        for parent,key,level,angle,j,camera,room in study.cases(g):
            with study.scenes.view(camera,room):
                for role in study.ROLES:
                    r=next(rows)
                    assert all(r[k]==v for k,v in key.items())
                    assert (r['previous'],r['level'],r['angle'],r['offer'],r['role'])==(
                        parent['seed'],level,angle,j,role)
                    view=verify(parent,r,level,role,engine)
                    if role=='reset':
                        base=r
                    assert r['recovery']==base['recovery']
                    assert r['trace'][0]['measured']==base['trace'][0]['measured']
                    if level is None:
                        waits[role].append(dict(seed=r['seed'],allowed=any(t['started'] for t in view['trace']),
                                                wrote=any(any(t['issued']) for t in view['trace'])))
                        continue
                    changed=next((u['i'] for u,t in zip(r['trace'],base['trace'],strict=True)
                                  if u['issued']!=t['issued']),None)
                    w=next((t['readout']['weights'] for t in r['trace'] if t['readout']),None)
                    groups[role].append(dict(audit.panel_score.metrics(view),group=g,offer=j,
                                             previous=parent['seed'],first_change=changed,weights=w))
    assert next(rows,None) is None
    return groups,waits,{str(path):sha256(path.read_bytes()).hexdigest()},process_time()-start


def grade(groups,waits):
    scores={k:audit.panel_score.summary(rs) for k,rs in groups.items()}
    for k,s in scores.items():
        s['changed']=sum(r['first_change'] is not None for r in groups[k])
    effects={k:{b:audit.comparison(groups[k],groups[b]) for b in groups if b!=k}
             for k in ('carry','return')}
    def test(k):
        def gains(b):
            e=effects[k][b]
            return (e['net']>=3 and e['triple']>=2 and e['net']>max(e['pair_group'])
                    and e['pair_losses']<=2 and not e['new_misses'])
        behavior=gains('reset') and gains('rotated') and not scores[k]['early']
        return dict(behavior=behavior,motion=audit.audit.movement(scores[k],scores['reset']),
                    held_ok=not any(r['allowed'] or r['wrote'] for r in waits[k]))
    return dict(scores=scores,effects=effects,tests={k:test(k) for k in effects})


if __name__=='__main__':
    groups={k:[] for k in study.ROLES}
    waits={k:[] for k in groups}
    hashes={}
    cpu=0.
    with ProcessPoolExecutor(4) as pool:
        for g,w,h,c in pool.map(group,range(4)):
            for k in groups:
                groups[k].extend(g[k])
                waits[k].extend(w[k])
            hashes.update(h)
            cpu+=c
    assert all(len(r)==24 for r in groups.values()) and all(len(w)==4 for w in waits.values())
    d=dict(grade(groups,waits),groups=groups,waits=waits,hashes=hashes)
    (study.ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
    for k,s in d['scores'].items():
        print(k,s['active'],s['pair'],s['triple'],s['all_active'],s['misses'],s['ends'],s['changed'])
    print(d['tests'],'CPU',cpu)
