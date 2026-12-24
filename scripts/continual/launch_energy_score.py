"""CL775. Reconstruct public histories and verify first-divergence collisions."""
from hashlib import sha256
import json
from statistics import median
from time import process_time
from unittest.mock import patch

from . import launch_energy as sim, lift_interval_score as audit


def compare(a,b,hit):
    assert all(a[k]==b[k] for k in ('seed','flex','sign','mode','swap','role'))
    x,y=a['contacts'],b['contacts']
    assert x[:hit-1]==y[:hit-1]
    if min(len(x),len(y))<hit:
        assert a['trace']==b['trace'] and x==y and a['end']==b['end']
        return None
    r,s=x[hit-1],y[hit-1]
    assert all(r[k]==s[k] for k in ('time','speed','radius','z'))
    assert r['outgoing'][:2]==s['outgoing'][:2]
    assert r['outgoing'][2]<s['outgoing'][2]
    t=r['time']
    def before(row):
        return [p for p in row['detections'] if p['gate']['read']<=t]
    assert before(a)==before(b)
    assert all(j==k for j,k in zip(a['trace'],b['trace'],strict=True) if j['i']/30<=t)
    def first(key):
        return next((j['i']/30 for j,k in zip(a['trace'],b['trace']) if j[key]!=k[key]),None)
    motion=first('measured')
    lead=None
    if min(len(x),len(y))>hit and motion is not None:
        lead=1000*(min(x[hit]['time'],y[hit]['time'])-motion)
    return dict(seed=a['seed'],flex=a['flex'],time=t,dv=s['outgoing'][2]-r['outgoing'][2],
                rise=1000*(s['rise']-r['rise']),write=first('issued'),motion=motion,lead=lead)


def records(verify):
    groups={role:[] for role in sim.ROLES}
    hashes={}
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(sim.SCRIPT) as engine:
        for i in range(4):
            path=sim.ROOT/f'part-{i}.json.gz'
            hashes[str(path)]=sha256(path.read_bytes()).hexdigest()
            for (key,arm),r in zip(sim.plans(i),sim.play.read(path),strict=True):
                assert all(r[k]==v for k,v in key.items()) and r['arm']==arm and r['role']=='gradual'
                if verify:
                    with patch.object(sim.play.desk,'World',sim.law(arm)):
                        audit.verify(r,engine)
                groups[arm].append(r)
    return groups,hashes


def score(groups):
    metrics={k:[] for k in groups}
    scores={}
    for k,rows in groups.items():
        for r in rows:
            m=audit.metrics(r,r)
            del m['difference']
            metrics[k].append(m)
        pairs=metrics[k]
        intervals=[1000*(r['contacts'][2][3]-r['contacts'][1][3]) for r in pairs if len(r['contacts'])>=3]
        scores[k]=dict(audit.summarize(pairs),gap=median(intervals),n3=len(intervals),
                       through_flex=sum(x['triple'] and x['flex'] for x in pairs),
                       third_fourth=sum(x['active'][2:4]==[True]*2 for x in pairs))
    effects={}
    for a,b,h in [('low','second',2),('low','later',3),('later','both',2),('second','both',3)]:
        changes=[compare(x,y,h) for x,y in zip(groups[a],groups[b],strict=True)]
        result=audit.paired.contrast(metrics[b],metrics[a])
        seeds={x['seed'] for x in result['records'] if x['triple']>0}
        passed=result['triple']>=3 and len(seeds)>=2 and result['triple_flex']>0 and result['net']>=0
        effects[b+'-'+a]=dict(result,changes=changes,passed=passed)
    return dict(effects=effects,metrics=metrics,scores=scores)


if __name__=='__main__':
    start=process_time()
    groups,hashes=records(True)
    result=dict(score(groups),hashes=hashes)
    for k,r in result['scores'].items():
        print(k,r['active'],r['pair'],r['triple'],r['third_fourth'],r['all_active'],r['target_hits'],r['ends'])
    for k,v in result['effects'].items():
        print(k,v['passed'],v['triple_wins'],v['triple_losses'],v['net'],v['triple_flex'])
    (sim.ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('CPU',process_time()-start)
