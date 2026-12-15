"""CL112. Score before updating, compare unaltered nominal and payload panels."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import motion_memory as job,payload_score as payload,authority,opening
from .motion_memory import ROOT,ROLES,PLAN,H,Stroke,references
from .live_score import _read,_write,digest


def endpoint(eta):
    return min(30,int(np.floor(eta))-2)


def archived(data,ids,limits):
    out = []
    for i,launch in enumerate(ids):
        end = endpoint(data['eta'][i])
        q = np.vstack([data['q0'][i,:5],data['encoder'][i,1,:end]])
        if end<=H or not np.isfinite(q).all():
            continue
        ref = references(data['ref'][i],data['tape'][i],limits)[:end+1]
        approach = data['approach'][i,1]
        hit = bool(approach[18]==1 and approach[0]*60<=end+1.e-8)
        out.append(Stroke(int(launch),bool(data['win'][i,1]),True,hit,end,q,ref))
    return out


def games(files,F,bank,limits):
    from .opening import folder
    out = []
    count = 0
    for slot in range(4):
        root = folder(slot,'stock')
        meta = root/'fixed.json'
        files.add(meta)
        for i,h in enumerate(_read(meta)['files']):
            path = root/f'fixed-{i:02}.json.gz'
            assert digest(path)==h
            files.add(path)
            for p in _read(path)['points']:
                for k,w in enumerate(p['windows']):
                    count += 1
                    ticks = w['ticks']
                    first = {a:np.array(b) for a,b in ticks[0].items()}
                    tape = F.gesture(first,limits,bank,1)
                    _,eta = F.Q.K.predict(first['x'],bank)
                    end = endpoint(eta)
                    if end<=H or len(ticks)<=end:
                        continue
                    q = np.array([t['q'][:5] for t in ticks[:end+1]])
                    ref = references(first['ref'],tape,limits)[:end+1]
                    np.testing.assert_allclose(ref,[t['ref'][:5] for t in ticks[:end+1]],atol=1.e-9,rtol=0.)
                    contact = p['placements']['delivered'][k].get('near_contact')
                    hit = bool(contact and contact['time']*60<=w['t']+end+1.e-8)
                    out.append(Stroke(p['card']['id'],p['credit'][k]['legal'],k>0,hit,end,q,ref))
    return out,count


def distances(arm,stream,pred):
    true = np.stack([s.q[s.end] for s in stream])
    target = arm.pose(true)[:,None,:]
    est = arm.pose(pred.reshape(-1,5)).reshape(len(true),-1,6)
    center = np.linalg.norm(est[:,:,:3]-target[:,:,:3],axis=2)*1000
    normal = np.degrees(np.arccos(np.clip((est[:,:,3:]*target[:,:,3:]).sum(2),-1,1)))
    joint = abs(pred-true[:,None]).mean(2)
    return center,normal,joint


def forecast(arm,train,stream):
    agent = job.Learner()
    for s in train:
        agent.observe(s,practice=True)
    def revisit():
        return distances(arm,train[:20],np.stack([agent.predict(s) for s in train[:20]]))[0].mean(0)
    before = revisit()
    pred = []
    for step in stream:
        pred.append(agent.predict(step))
        agent.observe(step)
    return np.stack(pred),before,revisit(),sum(s.end-H for s in stream)


def assess(arm,train,stream,count):
    pred,before,after,writes = forecast(arm,train,stream)
    err,angle,rad = distances(arm,stream,pred)
    ids = np.array([x.launch for x in stream])
    earned = np.array([x.earned for x in stream])
    prior_hit = np.array([x.early_hit for x in stream])
    def metrics(mask):
        rows = {}
        for k,label in enumerate(ROLES):
            errors = err[mask,k]
            gain = err[:,k]-err[:,0]
            left = [gain[mask&(ids!=i)].mean() for i in set(ids[mask])]
            rows[label] = dict(mm=float(errors.mean()),first=float(errors[0]),first5=float(errors[:5].mean()),
                           deg=float(angle[mask,k].mean()),joint=float(rad[mask,k].mean()),
                           worst_without_one=float(min(left)),revisit=[float(before[k]),float(after[k])])
        return rows
    scores = metrics(earned)
    def beats(label,ratio=1.):
        return scores['carry']['mm']<ratio*scores[label]['mm']
    useful = all(beats(k,r) and scores[k]['worst_without_one']>0 for k,r in [('constant',.8),('cold',.9)])
    online = beats('frozen',.9) and beats('wins') and beats('faults') and after[0]<1.1*before[0]
    return dict(n=len(stream),earned_n=int(earned.sum()),missing=count-len(stream),prior_hit=int(prior_hit.sum()),
                transitions=writes,useful=useful,online=bool(online),better_global=beats('global'),
                metrics=scores,all=metrics(np.ones(len(stream),bool)),clean=metrics(earned&~prior_hit),
                launches=ids.tolist(),is_earned=earned.tolist(),errors=err.tolist(),pred=pred.tolist())


def report():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt1065_rotary_transfer as body,tt2054_live_policy as F
    start = process_time()
    files = {Path(__file__),PLAN,body.MODEL,authority.DATA,F.BANK,payload.base.ROOT/'cases.json'}
    files.update(Path(m.__file__) for m in (job,body,F,F.Q.L,F.Q.T,F.Q.K,F.W.M,payload,opening))
    arm = body.Arm()
    with np.load(F.BANK) as f,np.load(authority.DATA) as g:
        bank,limits = dict(f),g['limits'][0]
    ids = [r['launch'] for r in _read(payload.base.ROOT/'cases.json')['rows']]
    panels = {}
    for role in ('original','light','heavy'):
        d,_ = payload.load(role)
        files.add(payload.ROOT/f'{role}.json')
        if role=='original':
            train = archived({k:v[61:] for k,v in d.items()},ids[61:],limits)
            panels['games'] = games(files,F,bank,limits)
        panels[role] = archived(d,ids[:61],limits),61
    earlier = set(s.launch for s in train)
    assert all(earlier.isdisjoint(s.launch for s in cases) for cases,_ in panels.values())
    assert len(train)==142
    result = {k:assess(arm,train,seq,n) for k,(seq,n) in panels.items()}
    nominal = [result[k] for k in ('games','original')]
    return dict(panels=result,prior=len(train),transitions=sum(s.end-H for s in train),
            useful=all(v['useful'] for v in nominal),better_global=all(v['better_global'] for v in nominal),
            online=any(v['online'] for v in nominal) and sum(v['online'] for v in result.values())>=2,
            cpu=process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print({k:v for k,v in d.items() if k not in ('pins','panels')})
    for k,p in d['panels'].items():
        print(k,p['n'],p['missing'],p['prior_hit'],p['earned_n'],p['useful'],p['online'])
        print({name:round(m['mm'],2) for name,m in p['metrics'].items()})
