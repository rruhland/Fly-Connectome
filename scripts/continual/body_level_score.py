"""CL830. Verify initial evidence, uninterrupted actuator response and outcomes."""
from hashlib import sha256
import json
from math import atan2,degrees
from statistics import median
from time import process_time
from unittest.mock import patch
import numpy as np
from . import body_level as study, learned_ready_score as audit

baseline,sim=study.baseline,study.sim


def verify(r,key,level,angle,j,role,estimate,engine):
    assert all(r[k]==v for k,v in key.items())
    assert (r['level'],r['angle'],r['offer'],r['role'],r['estimate'])==(level,angle,j,role,estimate)
    prefix=study.start(engine,key,estimate)
    assert r['prefix']==prefix
    origin=np.asarray(prefix['origin'])
    assert abs(origin).max()<=1 and origin[0]==origin[4]==0
    trace=[audit.relative(t,origin) for t in r['trace']]
    view=dict(r,trace=trace)
    def tick(header,obs):
        return audit.relative(engine(None,obs),origin)
    with study.ready.prepared(angle,level,prefix):
        audit.audit.verify(view,tick)
        rig=sim.motor.prior.rig_for(key['mode'],key['flex'])[0]
        w=sim.play.desk.World(rig,key['seed'],'drop')
        normal=w.sample(-.5).rotation[:,2]
        realized=degrees(atan2(normal[1],normal[2]))
    u=np.array([v['issued'] for v in prefix['prep']+r['trace']])
    delta=abs(np.diff(u,axis=0,prepend=0.))
    assert abs(u).max()<=3 and delta.max()<=8*audit.TICK and delta[:30].max()<=2*audit.TICK
    assert not delta[30].any()
    q=np.array([v['measured'] for v in prefix['prep']+r['trace'][:1]])
    path=np.linalg.norm(np.diff(q,axis=0),axis=1)
    return view,dict(realized=realized,estimate=estimate,prep_path=float(path.sum()),
                     prep_residual=float(path[-6:].sum()),peak=float(path.max()))


def measured_motion(view):
    # A reduced steady gain can leave a fixed encoder offset even at rest.
    # Time the response to play relative to measured Ready, not its target.
    origin=np.asarray(view['trace'][0]['measured'])
    return next((t['i']/30 for t in view['trace']
                 if abs(np.asarray(t['measured'])-origin).max()>=.17),None)


def load():
    observations=study.ROOT/'observations.json'
    assert json.loads(observations.read_text())==json.loads(json.dumps(study.collect()))
    prior=json.loads((baseline.ROOT/'results.json').read_text())
    groups,waits,hashes=prior['groups'],prior['waits'],prior['hashes']
    hashes[str(observations)]=sha256(observations.read_bytes()).hexdigest()
    for k in study.ROLES:
        groups[k]=[]
        waits[k]=[]
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(study.SCRIPT) as engine:
        for g in range(4):
            p=study.path(g)
            b=baseline.path(g)
            assert sha256(b.read_bytes()).hexdigest()==hashes[str(b)]
            hashes[str(p)]=sha256(p.read_bytes()).hexdigest()
            with baseline.scene.view(g,20+g):
                for r,args in zip(sim.play.read(p),study.cases(g),strict=True):
                    v,info=verify(r,*args,engine)
                    k=r['role']
                    if r['level'] is None:
                        waits[k].append(dict(seed=v['seed'],allowed=any(t['started'] for t in v['trace']),
                                             wrote=any(any(t['issued']) for t in v['trace']),**info))
                    else:
                        m=audit.panel_score.metrics(v)
                        m['threshold_from_target']=m['motion']
                        m['motion']=measured_motion(v)
                        groups[k].append(dict(m,group=g,offer=r['offer'],**info))
    return groups,waits,hashes


def grade(groups,waits):
    scores={k:audit.panel_score.summary(g) for k,g in groups.items()}
    effects={k:audit.comparison(groups['body'],groups[k]) for k in ('learn','exact')}
    a,b=effects['learn'],effects['exact']
    s,v=scores['body'],scores['learn']
    tests=dict(active=a['net']>=3 and a['triple']>=2,protected=a['pair_losses']<=1,
               tilt=min(a['pair_angle'][::2])>=1,exact=b['net']>=-1 and b['triple']>=-1,
               permission=not a['new_misses'] and not s['early'] and not any(
                   r['allowed'] or r['wrote'] for r in waits['body']),
               height=s['target_hits']>=v['target_hits'],edge=s['ends'].get('edge',0)<v['ends'].get('edge',0),
               motion=audit.audit.movement(s,v))
    preparation={k:dict(residual=max(r['prep_residual'] for r in groups[k]),
                        peak=max(r['peak'] for r in groups[k]),median=median(abs(r['realized']) for r in groups[k]),
                        worst=max(abs(r['realized']) for r in groups[k])) for k in study.ROLES}
    return dict(scores=scores,effects=effects,tests=tests,preparation=preparation,passed=all(tests.values()))


if __name__=='__main__':
    start=process_time()
    groups,waits,hashes=load()
    d=dict(grade(groups,waits),groups=groups,waits=waits,hashes=hashes)
    (study.ROOT/'results.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    for k in ('learn','body','exact'):
        v=d['scores'][k]
        print(k,v['active'],v['pair'],v['triple'],v['all_active'],v['target_hits'],v['misses'],v['ends'])
    print(d['tests'],d['preparation'],'CPU',process_time()-start)
