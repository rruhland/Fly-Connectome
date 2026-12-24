"""CL811. Validate each history using its own serialized public state."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from time import process_time
from unittest.mock import patch
from . import scene_switch as study, scene_ready_score as prior

sim,learner,scenes=study.sim,study.learner,study.study


def load(g):
    import cv2
    cv2.setNumThreads(1)
    started=process_time()
    p=study.path(g)
    rows=iter(sim.play.read(p))
    memory={k:[] for k in study.ROLES}
    groups={k:[] for k in study.ROLES}
    waits={k:[] for k in study.ROLES}
    renders=0
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(study.SCRIPT) as engine, \
         patch.object(learner,'recall',study.recall):
        for key,level,angle,j,camera,room,pattern in study.cases(g):
            uses=[next(rows) for _ in study.ROLES]
            trials=next(rows)
            renders+=len(trials)
            assert set(r['trial'] for r in uses)==set(range(len(trials)))
            with scenes.view(camera,room,study.ROLLS):
                seen={}
                for role,u in zip(study.ROLES,uses,strict=True):
                    assert u['role']==role
                    i=u['trial']
                    r={**trials[i],**u}
                    assert (r['level'],r['angle'],r['offer'])==(level,angle,j)
                    assert all(r[k]==v for k,v in key.items())
                    execute,timing=study.simulation(engine,role,pattern)
                    assert seen.setdefault(i,timing)==timing
                    view,prep,memory[role]=prior.verify(r,key,memory[role],execute)
                    if role in ('reset','bank','first','oldest','latest') and j in (0,1):
                        assert i==0 or r['estimate'] is not None
                    if level is None:
                        assert prep['added']==0
                        waits[role].append(dict(seed=r['seed'],allowed=any(t['started'] for t in view['trace']),
                                            wrote=any(any(t['issued']) for t in view['trace']),**prep))
                    else:
                        groups[role].append(dict(prior.audit.panel_score.metrics(view),group=g,
                                               offer=j,timing=timing,**prep))
    assert next(rows,None) is None
    return groups,waits,{str(p):sha256(p.read_bytes()).hexdigest()},renders,process_time()-started


def subset(groups,fn):
    rows={k:[r for r in rs if fn(r)] for k,rs in groups.items()}
    out=prior.subset(rows,lambda r:True)
    for k in out['effects']:
        out['effects'][k]=prior.audit.comparison(rows['bank'],rows[k],(-2.,0.,2.))
    return out


def grade(groups,waits):
    full=subset(groups,lambda r:True)
    later=subset(groups,lambda r:r['offer']>=2)
    novel=subset(groups,lambda r:r['offer']<2)
    e=later['effects']
    d=e['reset']
    s=later['scores']
    success=(d['net']>=4 and d['net']>max(d['pair_group']) and d['triple']>=2
             and min(d['pair_angle'][::2])>0 and d['level_lost']<=1
             and not full['effects']['reset']['new_misses'] and not full['scores']['bank']['early']
             and not any(r['matched'] for r in groups['bank'] if r['offer']<2)
             and not any(r['allowed'] or r['wrote'] for r in waits['bank']))
    def gain(k):
        return e[k]['net']>=2 and e[k]['triple']>=1 and e[k]['net']>max(e[k]['pair_group'])
    multiple=success and gain('first') and gain('latest')
    revision=multiple and gain('oldest')
    motion=prior.audit.audit.movement(s['bank'],s['reset'])
    return dict(later=later,novel=novel,full=full,success=success,multiple=multiple,
                revision=revision,motion=motion)


if __name__=='__main__':
    groups={k:[] for k in study.ROLES}
    waits={k:[] for k in study.ROLES}
    hashes={}
    cpu=n=0
    with ProcessPoolExecutor(4) as pool:
        for g,w,h,r,c in pool.map(load,range(4)):
            hashes.update(h)
            n+=r
            cpu+=c
            for k in groups:
                groups[k].extend(g[k])
                waits[k].extend(w[k])
    d=dict(grade(groups,waits),groups=groups,waits=waits,hashes=hashes,renders=n)
    (study.ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
    for k,s in d['later']['scores'].items():
        print(k,s['active'],s['pair'],s['triple'],s['all_active'],s['angle_mae'],s['misses'],s['ends'])
    print(d['success'],d['multiple'],d['revision'],d['motion'],'renders',n,'CPU',cpu)
