"""CL799. Verify simulated orientation assistance, readiness and paid motion."""
from hashlib import sha256
import json
from math import isclose
from time import process_time
from unittest.mock import patch
from . import mount_credit as study, unseen_mount_score as old, flight_direction_score as direction

experiment,sim,audit=study.experiment,study.sim,old.audit
med=old.old.med


def measure(r,b,world):
    offset=r['angle']
    first=None
    for t in r['trace']:
        a=t['readout']
        if not a or r['role']=='plain':
            continue
        use=offset if r['role']=='early' or t['effect']['n'] else 0
        assert a['offset']==use
        shaft=t['obs']['shaft']
        raw=direction.aim(shaft['vy']) if shaft else a['pitch']
        assert isclose(a['aim'],raw-use,abs_tol=1.e-9)
        if use and first is None:
            first=t['i']/30
    m=old.metrics(r)
    change=audit.change(b,r)
    if change['write'] is not None:
        assert first is not None and change['write']>=first
    normal=None
    if len(r['contacts'])>=2:
        hit=r['contacts'][1]['time']
        frame=world.sample(hit)
        import math
        normal=math.degrees(math.atan2(frame.rotation[1,2],frame.rotation[2,2]))
    return dict(m,difference=change,normal=normal,request=first)


def load():
    hashes={}
    expected=json.loads((experiment.ROOT/'results.json').read_text())['hashes']
    groups={k:[] for k in study.ROLES}
    waits={k:[] for k in groups}
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(study.SCRIPT) as engine, \
            sim.play.engine(experiment.base.SCRIPT) as baseline:
        for a in (-3,3):
            for group in range(4):
                for role in groups:
                    path=study.path(role,a,group)
                    hashes[str(path)]=sha256(path.read_bytes()).hexdigest()
                    rows=sim.play.read(path)
                    if role=='plain':
                        assert hashes[str(path)]==expected[str(path)]
                        original=rows
                    for r,b,(key,level,j) in zip(rows,original,experiment.cases(group),strict=True):
                        assert all(r[k]==v for k,v in key.items()) and r['role']==role
                        assert (r['angle'],r['level'],r['offer'])==(a,level,j)
                        with experiment.mount(a,level):
                            step=experiment.base.exchange(baseline,None) if role=='plain' else study.assist(engine,a)
                            audit.verify(r,step)
                            if level is None:
                                waits[role].append(dict(seed=r['seed'],angle=a,allowed=any(t['started'] for t in r['trace']),
                                             wrote=any(any(t['issued']) for t in r['trace'])))
                            else:
                                rig=sim.motor.prior.rig_for(r['mode'],r['flex'])[0]
                                w=sim.play.desk.World(rig,r['seed'],'drop')
                                if r['swap']:
                                    w.flex.omega*=1.27
                                step=sim.motor.prior.exchange(step,r['sign'],r['swap'])
                                for t in r['trace']:
                                    out=step(role if t['i']==-15 else None,t['obs'])
                                    w.advance(t['i'],out['steps'])
                                assert w.hits==r['contacts']
                                groups[role].append(measure(r,b,w))
    return groups,waits,hashes


def summarize(g):
    s=old.summary(g)
    def lead(r):
        return 1000*(r['contacts'][1][3]-r['difference']['motion'])
    leads=[lead(r) for r in g if len(r['contacts'])>1 and r['difference']['motion'] is not None]
    return dict(s,normal=med([r['normal'] for r in g if r['normal'] is not None]),
                before=sum(t>0 for t in leads),lead=med(leads),speed=med([r['contacts'][1][0] for r in g if len(r['contacts'])>1]))


def grade(groups,waits):
    scores={k:summarize(g) for k,g in groups.items()}
    by_angle={k:[summarize([r for r in g if r['angle']==a]) for a in (-3,3)] for k,g in groups.items()}
    passed={k:(s['pair']>=4 and min(v['pair'] for v in by_angle[k])>0 and s['triple']>=2
               and s['active'][1]>=scores['plain']['active'][1] and not s['early']
               and not any(r['wrote'] or r['allowed'] for r in waits[k])) for k,s in scores.items()}
    return dict(scores=scores,by_angle=by_angle,passed=passed)


if __name__=='__main__':
    start=process_time()
    groups,waits,hashes=load()
    d=dict(grade(groups,waits),groups=groups,waits=waits,hashes=hashes)
    (study.ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
    for k,s in d['scores'].items():
        print(k,s['active'],s['pair'],s['triple'],s['all_active'],s['hits'],s['before'])
    print(d['passed'],'CPU',process_time()-start)
