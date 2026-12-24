"""CL857. Check unchanged exposure times and reissue both schedules."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from statistics import median
import subprocess
from time import process_time
from unittest.mock import patch
from . import host_delivery as study, response_recall_score as source, face_response

run,sim=study.run,study.sim
ROOT=study.ROOT
ROLES=('original','fitted')


def timing(row,cost):
    frames=[]
    batches=[]
    done=False
    events=iter(row['detections'])
    for t in row['trace']:
        if done:
            assert not t['obs']['samples']
            continue
        now=t['i']/30
        batches.append(len(t['obs']['samples']))
        for x in t['obs']['samples']:
            f=next(events)
            time=f['gate']['stamp']
            assert now==f['gate']['read']
            assert now-1/30-1.e-12<time+cost/1000<=now+1.e-12
            if f['wrist']:
                assert f['wrist']['stamp']+.001<=now+1.e-12
            frames.append([time,now])
        done=t['stopped']
    assert next(events,None) is None
    return dict(seed=row['seed'],frames=frames,batches=batches)


def packets(row,cost_ms):
    # Reconstruct CL743 packets with this receiver's measured allowance.
    reads,marks=face_response.public(row)
    out=[]
    i=0
    for r,t in zip(reads,row['trace'],strict=True):
        now=r['time']
        frames=[]
        while i<len(marks) and marks[i]['read']<=now:
            d=marks[i]
            assert d['read']==now and d['stamp']+cost_ms/1000<=now
            frames.append([d['stamp'],d['face']])
            i+=1
        out.append(dict(now=now,q=r['q'].tolist(),u=t['issued'][1:4],frames=frames))
    assert i==len(marks)
    return out


def verify(g):
    start=process_time()
    cfg=json.loads(study.CAL.read_text())
    jobs=study.jobs(g)
    data=[]
    before=iter(r for r in sim.play.read(run.path(g//3,0)) if r['role']=='play' and (r['seed']-85401)//3==g)
    mech='alternate' if run.alternate(g) else 'original'
    with (run.view(g),patch.object(sim.motor.long_offer,'LAST',59),
          run.study.control.calibrated_engine(run.SCRIPT,(d for c,d in jobs for _ in ROLES)) as motor,
          subprocess.Popen(['node',str(source.PLANT),mech],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                           text=True) as actuator):
        for (case,d),baseline,updated in zip(jobs,before,sim.play.read(study.path(g)),strict=True):
            assert baseline['prefix']==updated['prefix']
            diff=next((t['i'] for t,u in zip(baseline['trace'],updated['trace'],strict=True)
                       if t['issued']!=u['issued']),None)
            timeline=None
            for k,r,cost in zip(ROLES,(baseline,updated),(9.,cfg['cutoff_ms']),strict=True):
                with patch.object(face_response,'packets',lambda row:packets(row,cost)):
                    view,info=source.prior.verify(r,*run.arguments(case,'play'),run.bind(motor,g,'play',[]))
                flow=timing(r,cost)
                if timeline is not None:
                    assert all(a[0]==b[0] and b[1]<=a[1] for a,b in zip(timeline,flow['frames']))
                timeline=flow['frames']
                if r['level'] is None:
                    m=dict(seed=r['seed'],allowed=any(t['started'] for t in view['trace']),
                           wrote=any(any(t['issued']) for t in view['trace']),**info)
                    h=None
                else:
                    m=source.full.measure(view,info,g)
                    m.update(first_change=diff)
                    h=source.hold.audit(dict(r,role=k),actuator)
                data.append((k,m,h,flow))
    assert actuator.returncode==0
    return data,process_time()-start


def grade(groups,waits,holds,flows):
    summaries={k:source.prior.audit.panel_score.summary(v) for k,v in groups.items()}
    def summarize(rows):
        delays=[1000*(t-s) for r in rows for s,t in r['frames']]
        sizes=Counter(n for r in rows for n in r['batches'])
        return dict(n=len(delays),age=median(delays),max=max(delays),batches=dict(sorted(sizes.items())))
    pairs=[(a,b) for r,s in zip(flows['original'],flows['fitted'],strict=True) for a,b in zip(r['frames'],s['frames'])]
    effect=source.prior.audit.comparison(groups['fitted'],groups['original'])
    for field in ('pair','triple'):
        effect[field+'_group']=[sum(t[field] for t,r in zip(effect['records'],groups['fitted'],strict=True)
                                   if r['group']==g) for g in range(6)]
    return dict(scores=summaries,effect=effect,common=len(pairs),advanced=sum(b[1]<a[1] for a,b in pairs),
                host={k:summarize(v) for k,v in flows.items()},settle=source.comparison.paired_holds(holds,ROLES),
                early={k:v['early']+sum(w['allowed'] or w['wrote'] for w in waits[k]) for k,v in summaries.items()})


if __name__=='__main__':
    start=process_time()
    assert json.loads(study.CAL.read_text())==study.calibrate()
    hashes=source.inputs()
    for path in (study.CAL,*[study.path(g) for g in range(6)]):
        hashes[str(path)]=sha256(path.read_bytes()).hexdigest()
    groups,waits,flows=({k:[] for k in ROLES} for _ in range(3))
    holds=[]
    with ProcessPoolExecutor(3) as pool:
        cpu=0.
        for data,t in pool.map(verify,range(6)):
            cpu+=t
            for k,m,h,f in data:
                flows[k].append(f)
                if h is None:
                    waits[k].append(m)
                else:
                    groups[k].append(m)
                    holds.append(h)
    d=dict(grade(groups,waits,holds,flows),groups=groups,waits=waits,holds=holds,flows=flows,hashes=hashes)
    (ROOT/'results.json').write_text(json.dumps(d,separators=(',',':'),allow_nan=False)+'\n')
    print(d['host'],d['advanced'],d['early'],'CPU',cpu+process_time()-start)
