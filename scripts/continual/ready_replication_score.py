"""CL803. Verify the complete stream including initial Ready and the held interval."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from time import process_time
from unittest.mock import patch
from . import ready_replication as study, learned_ready_score as audit

run=study.prior
sim=run.sim


def group(index):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    hashes={}
    grades={k:[] for k in run.ROLES}
    waits={k:[] for k in grades}
    with study.panel(),patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(run.SCRIPT) as engine, \
            run.study.optics(index):
        for mode in grades:
            path=run.path(mode,index)
            hashes[str(path)]=sha256(path.read_bytes()).hexdigest()
            rows=sim.play.read(path)
            memory=[0.,0.]
            if mode=='online':
                online=rows
                first_valid=rows[0]['after'][1]>1.e-8
            else:
                assert rows[0]['trace']==online[0]['trace']
                if mode=='frozen':
                    assert rows[1]['trace']==online[1]['trace']
            for r,(key,level,angle,j) in zip(rows,study.cases(index),strict=True):
                assert all(r[k]==v for k,v in key.items()) and r['role']==mode
                assert (r['angle'],r['level'],r['offer'])==(angle,level,j)
                view,prep=audit.validate(r,key,engine,memory)
                if level is None:
                    assert memory==r['after']
                    waits[mode].append(dict(seed=r['seed'],allowed=any(t['started'] for t in view['trace']),
                                             wrote=any(any(t['issued']) for t in view['trace']),**prep))
                else:
                    grades[mode].append(dict(audit.panel_score.metrics(view),group=index,offer=j,**prep))
                memory=r['after']
    return grades,waits,hashes,process_time()-start,first_valid


def first_offer(grades,waits,first_valid):
    # Freezing an empty statistic is exactly reset for the entire history.
    # Preserve the additional first-informative comparator in all reports.
    role='frozen' if first_valid else 'reset'
    grades['first']=[dict(r,role='first') for r in grades[role]]
    waits['first']=waits[role].copy()
    return role


def grade(groups,waits):
    def subset(fn):
        g={k:[r for r in rows if fn(r)] for k,rows in groups.items()}
        scores={k:audit.summary(v) for k,v in g.items()}
        effects={}
        for k,b in [('online','reset'),('frozen','reset'),('online','frozen'),('online','first'),('first','reset')]:
            e=audit.comparison(g[k],g[b],angles=(-2.,0.,2.))
            effects[k+'_'+b]=e
        return dict(scores=scores,effects=effects)
    full=subset(lambda r:True)
    later=subset(lambda r:r['offer']>0)
    initial=subset(lambda r:r['offer']==0)
    def passed(k):
        d=later['effects'][k+'_reset']
        return (d['net']>=5 and d['net']>max(d['pair_group']) and d['triple']>=3 and
                min(d['pair_angle'][::2])>0 and d['level_lost']<=1 and not d['new_misses']
                and not full['scores'][k]['early'] and not any(r['allowed'] or r['wrote'] for r in waits[k]))
    a=later['effects']['online_first']
    continued=(passed('online') and a['net']>=3 and a['triple']>=2 and a['net']>max(a['pair_group'])
               and a['triple']>max(a['triple_group']))
    return dict(full=full,initial=initial,later=later,success=passed('online'),
                frozen_success=passed('frozen'),first_success=passed('first'),continued=continued)


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        data=list(pool.map(group,range(4)))
    strict=[first_offer(part[0],part[1],part[4]) for part in data]
    def combine(i):
        return {k:[r for part in data for r in part[i][k]] for k in (*run.ROLES,'first')}
    groups,waits=combine(0),combine(1)
    hashes={k:v for part in data for k,v in part[2].items()}
    d=dict(grade(groups,waits),groups=groups,waits=waits,hashes=hashes,first_sources=strict)
    (study.ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
    for k,s in d['later']['scores'].items():
        print(k,s['active'],s['pair'],s['triple'],s['all_active'],s['angle_mae'],s['misses'],s['ends'])
    print('Success',d['success'],'Continued',d['continued'],'CPU',sum(p[3] for p in data))
