"""CL838 onward. Pair new policies with the fixed CL834 visual control."""
from hashlib import sha256
import json
from time import process_time
from unittest.mock import patch
from . import crossed_desk as panel

prior,sim=panel.fixed.prior,panel.sim


def cases(g,role):
    for key,level,angle,j,name,estimate in panel.cases(g):
        if name=='body':
            yield key,level,angle,j,role,estimate


def engine_for(engine,role):
    def tick(header,sample):
        return engine(dict(header,variant=role) if header is not None else None,sample)
    return tick


def generate(job):
    import cv2
    cv2.setNumThreads(1)
    root,script,role,g=job
    start=process_time()
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    rows=[]
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(script) as engine,panel.view(g):
        for key,level,angle,j,k,estimate in cases(g,role):
            prefix=panel.study.start(engine_for(engine,k),key,estimate)
            with panel.study.ready.prepared(angle,level,prefix):
                r=sim.motor.offer(key,k,model,lambda header,obs:engine(None,obs))
            rows.append(dict(r,level=level,angle=angle,offer=j,prefix=prefix,estimate=estimate))
    sim.play.save(root/f'{role}-{g}.json.gz',rows)
    print(g,role,flush=True)
    return process_time()-start


def audit(root,script,role):
    src=panel.ROOT/'results.json'
    old=json.loads(src.read_text())
    groups={k:old['groups'][k] for k in ('body','frozen')}
    waits={k:old['waits'][k] for k in groups}
    stat=groups[role]=[]
    held=waits[role]=[]
    hashes={str(src):sha256(src.read_bytes()).hexdigest()}
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(script) as engine:
        for g in range(6):
            path=root/f'{role}-{g}.json.gz'
            hashes[str(path)]=sha256(path.read_bytes()).hexdigest()
            assert sha256(panel.path(g).read_bytes()).hexdigest()==old['hashes'][str(panel.path(g))]
            base=[r for r in sim.play.read(panel.path(g)) if r['role']=='body']
            with panel.view(g):
                for r,args,b in zip(sim.play.read(path),cases(g,role),base,strict=True):
                    assert r['prefix']==b['prefix']
                    v,info=prior.verify(r,*args,engine_for(engine,role))
                    if r['level'] is None:
                        held.append(dict(seed=v['seed'],allowed=any(t['started'] for t in v['trace']),
                                         wrote=any(any(t['issued']) for t in v['trace']),**info))
                        continue
                    diff=None
                    for i,(t,a) in enumerate(zip(r['trace'],b['trace'],strict=True)):
                        assert t['obs']==a['obs'] and t['measured']==a['measured']
                        if t['issued']!=a['issued']:
                            diff=t['i']
                            break
                    m=prior.audit.panel_score.metrics(v)
                    m['motion']=prior.measured_motion(v)
                    stat.append(dict(m,group=g,offer=r['offer'],first_change=diff,**info))
    scores={k:prior.audit.panel_score.summary(v) for k,v in groups.items()}
    effects={k:prior.audit.comparison(stat,groups[k]) for k in ('body','frozen')}
    for e in effects.values():
        for field in ('pair','triple'):
            e[field+'_group']=[sum(t[field] for t,r in zip(e['records'],stat,strict=True)
                                   if r['group']==j) for j in range(6)]
    return dict(groups=groups,waits=waits,scores=scores,effects=effects,hashes=hashes)
