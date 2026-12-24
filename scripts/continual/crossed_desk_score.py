"""CL834. Re-render all empty images, replay actions and check every contact."""
from hashlib import sha256
import json
from time import process_time
from unittest.mock import patch
from . import crossed_desk as study

prior,sim=study.fixed.prior,study.sim


def load():
    src=study.ROOT/'observations.json'
    assert json.loads(src.read_text())==json.loads(json.dumps(study.collect()))
    groups={k:[] for k in study.ROLES}
    waits={k:[] for k in study.ROLES}
    hashes={str(src):sha256(src.read_bytes()).hexdigest()}
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(study.fixed.SCRIPT) as engine:
        for g in range(6):
            p=study.path(g)
            hashes[str(p)]=sha256(p.read_bytes()).hexdigest()
            with study.view(g):
                for r,args in zip(sim.play.read(p),study.cases(g),strict=True):
                    k=r['role']
                    v,info=prior.verify(r,*args,study.policy(engine,k))
                    if r['level'] is None:
                        waits[k].append(dict(seed=v['seed'],allowed=any(t['started'] for t in v['trace']),
                                             wrote=any(any(t['issued']) for t in v['trace']),**info))
                    else:
                        notes=[t['readout'] for t in v['trace'] if t['readout']]
                        changed=sum(any(w!=[0,.25,.5,.25,0,0,0,0] for w in a['weights']) for a in notes)
                        assert k!='frozen' or not changed
                        m=prior.audit.panel_score.metrics(v)
                        m['threshold_from_target']=m['motion']
                        m['motion']=prior.measured_motion(v)
                        groups[k].append(dict(m,group=g,offer=r['offer'],updates=changed,**info))
    return groups,waits,hashes


def grade(groups,waits):
    scores={k:prior.audit.panel_score.summary(v) for k,v in groups.items()}
    effects,tests={},{}
    a=scores['body']
    for k in ('learn','frozen'):
        b=scores[k]
        e=prior.audit.comparison(groups['body'],groups[k])
        for field in ('pair','triple'):
            values=[sum(t[field] for t,r in zip(e['records'],groups['body'],strict=True)
                        if r['group']==g) for g in range(6)]
            e[field+'_group']=values
            e[field+'_drop_best']=sum(values)-max(values)
        effects[k]=e
        pairs,triples=(4,2) if k=='learn' else (2,1)
        tests[k]=dict(counts=e['net']>=pairs and e['triple']>=triples and e['pair_trim']>0,
                      tilt=min(e['pair_angle'][::2])>0,tool=0<e['pair_flex']<e['net'],
                      losses=e['pair_losses']<=1,permission=not e['new_misses'] and not a['early'] and
                      not any(r['allowed'] or r['wrote'] for r in waits['body']),
                      height=a['target_hits']>=b['target_hits'],edge=a['ends'].get('edge',0)<=b['ends'].get('edge',0),
                      motion=prior.audit.audit.movement(a,b))
    return dict(scores=scores,effects=effects,tests=tests,passed={k:all(v.values()) for k,v in tests.items()})


if __name__=='__main__':
    start=process_time()
    groups,waits,hashes=load()
    d=dict(grade(groups,waits),groups=groups,waits=waits,hashes=hashes)
    (study.ROOT/'results.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    print(d['tests'],'CPU',process_time()-start)
