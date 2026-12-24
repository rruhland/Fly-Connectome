"""CL802. Replay new initial postures and update memory only from each offer."""
from hashlib import sha256
import json
from math import atan2, degrees
from statistics import mean, median
from time import process_time
from unittest.mock import patch
import numpy as np
from . import learned_ready as run

study,sim,audit=run.study,run.sim,run.prior.audit
panel_score=run.prior.panel_score
TICK=360/4096


def relative(t,origin):
    return dict(t,issued=(np.asarray(t['issued'])-origin).tolist(),
                measured=(np.asarray(t['measured'])-origin).tolist())


def validate(r,key,engine,memory):
    assert r['memory']==memory
    angles=run.empty_view(key,r['angle'],r['level'])
    assert angles==r['angles']
    estimate=run.old.Vertical(memory).read(median(angles) if angles else None)
    assert estimate==r['estimate']
    prefix=run.start(engine,key,estimate)
    assert prefix==r['prefix'] and len(prefix['prep'])==30
    origin=np.array(prefix['origin'])
    assert abs(origin).max()<=1 and origin[0]==origin[4]==0
    relative_row=dict(r,trace=[relative(t,origin) for t in r['trace']])
    def tick(header,sample):
        return relative(engine(None,sample),origin)
    with run.prepared(r['angle'],r['level'],prefix):
        audit.verify(relative_row,tick)
        rig=sim.motor.prior.rig_for(r['mode'],r['flex'])[0]
        w=sim.play.desk.World(rig,r['seed'],'drop')
        n=w.sample(-.5).rotation[:,2]
        actual=degrees(atan2(n[1],n[2]))
    commands=np.array([t['issued'] for t in prefix['prep']+r['trace']])
    delta=np.diff(commands,axis=0,prepend=0.)
    assert abs(commands).max()<=3 and abs(delta).max()<=8*TICK
    assert abs(delta[:30]).max()<=2*TICK
    assert np.all(commands[29]==origin)
    assert r['after']==run.update(r['role'],memory,r['trace'])
    q=np.array([t['measured'] for t in prefix['prep']]+[r['trace'][0]['measured']])
    path=np.linalg.norm(np.diff(q,axis=0),axis=1)
    metrics=dict(realized=actual,estimate=estimate,ready_target=float(origin.sum()),
                 prep_path=float(path.sum()),prep_residual=float(path[-6:].sum()),
                 prep_peak=float(path.max()),prep_writes=int(np.sum(np.any(delta[:30],axis=1))))
    return relative_row,metrics


def load():
    groups={k:[] for k in ('plain',*run.ROLES)}
    waits={k:[] for k in groups}
    hashes={}
    expected=json.loads((study.ROOT/'results.json').read_text())['hashes']
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(run.SCRIPT) as engine:
        for g in range(4):
            path=study.path(g)
            assert sha256(path.read_bytes()).hexdigest()==expected[str(path)]
            base=sim.play.read(path)
            for mode in groups:
                memory=[0.,0.]
                path=study.path(g) if mode=='plain' else run.path(mode,g)
                hashes[str(path)]=sha256(path.read_bytes()).hexdigest()
                rows=sim.play.read(path)
                if mode=='online':
                    online=rows
                with study.optics(g):
                    for r,b,(key,level,angle,j) in zip(rows,base,study.cases(g),strict=True):
                        assert all(r[k]==v for k,v in key.items()) and r['role']==mode
                        assert (r['angle'],r['level'],r['offer'])==(angle,level,j)
                        if mode=='plain':
                            view=r
                            prep=dict(realized=angle,estimate=None,ready_target=0.,prep_path=0.,
                                      prep_residual=0.,prep_peak=0.,prep_writes=0)
                        else:
                            view,prep=validate(r,key,engine,memory)
                            if j==0:
                                assert r['contacts']==b['contacts']
                                assert all(t['issued']==u['issued'] and np.allclose(t['measured'],u['measured'],atol=1.e-12,rtol=0)
                                           for t,u in zip(r['trace'],b['trace'],strict=True))
                            if mode=='reset' and j==0:
                                assert r['trace']==online[j]['trace']
                            if mode=='frozen' and j in (0,1):
                                assert r['trace']==online[j]['trace']
                            if level is None:
                                assert memory==r['after']
                            memory=r['after']
                        if level is None:
                            waits[mode].append(dict(seed=r['seed'],allowed=any(t['started'] for t in view['trace']),
                                         wrote=any(any(t['issued']) for t in view['trace']),**prep))
                        else:
                            m=panel_score.metrics(view)
                            groups[mode].append(dict(m,group=g,offer=j,**prep))
    return groups,waits,hashes


def summary(g):
    s=panel_score.summary(g)
    return dict(s,angle_mae=mean(abs(r['realized']) for r in g),
                within=sum(abs(r['realized'])<=1 for r in g),
                diagnostic_updates=sum(r['estimate'] is not None for r in g),
                prep_path=median(r['prep_path'] for r in g),prep_max=max(r['prep_path'] for r in g),
                prep_peak=max(r['prep_peak'] for r in g),residual=max(r['prep_residual'] for r in g))


def comparison(g,b,angles=(-2.5,0.,2.5)):
    e=audit.paired.contrast(g,b)
    for field,vals in [('group',range(4)),("angle",angles)]:
        for k in ('pair','triple'):
            e[k+'_'+field]=[sum(t[k] for t,r in zip(e['records'],g,strict=True) if r[field]==a) for a in vals]
    e['new_misses']=sum(v['gate'] is None and u['gate'] is not None for v,u in zip(g,b,strict=True))
    e['level_lost']=sum(t['pair']<0 and r['angle']==0 for t,r in zip(e['records'],g,strict=True))
    return e


def grade(groups,waits):
    def subset(fn):
        g={k:[r for r in rows if fn(r)] for k,rows in groups.items()}
        scores={k:summary(v) for k,v in g.items()}
        effects={k+'_'+b:comparison(g[k],g[b]) for k,b in [('online','plain'),('frozen','plain'),('online','frozen'),('online','reset'),('reset','plain')]}
        return dict(scores=scores,effects=effects)
    full=subset(lambda r:True)
    later=subset(lambda r:r['offer']>0)
    initial=subset(lambda r:r['offer']==0)
    effects=later['effects']
    d=effects['online_plain']
    a=effects['online_frozen']
    success=(d['net']>=5 and d['net']>max(d['pair_group']) and d['triple']>=3
             and min(d['pair_angle'][::2])>0 and d['level_lost']<=1 and not d['new_misses']
             and not full['scores']['online']['early'] and not any(r['allowed'] or r['wrote'] for r in waits['online']))
    continued=(success and a['net']>=3 and a['triple']>=2 and a['net']>max(a['pair_group'])
               and a['triple']>max(a['triple_group']))
    return dict(full=full,initial=initial,later=later,success=success,continued=continued)


if __name__=='__main__':
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    groups,waits,hashes=load()
    d=dict(grade(groups,waits),groups=groups,waits=waits,hashes=hashes)
    (run.ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
    for k,s in d['later']['scores'].items():
        print(k,s['active'],s['pair'],s['triple'],s['all_active'],s['angle_mae'],s['misses'],s['ends'])
    print('Alignment',d['success'],'Continued',d['continued'],'CPU',process_time()-start)
