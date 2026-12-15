"""CL246. Hold all feedback until a different launch, preserving chronological batches."""
from pathlib import Path
from time import process_time
import numpy as np
from . import tool_contrast_score as prior,tool_memory as agent
from .tool_contrast import digest,_read,_write,SHIFTS

ROOT = Path('artifacts/cl246_tool_memory')
ROLES = ('zero','frozen','cold','pooled','last','stay','binary','wins','faults','reset','full','exact')


def stream(model,mode,x,launch,block,slots,read):
    brain = agent.Memory(model,mode)
    decisions = []
    bounds = np.r_[0,np.nonzero(np.diff(launch))[0]+1,len(launch)]
    assert len(bounds)==len(set(launch))+1
    for start,stop in zip(bounds[:-1],bounds[1:]):
        if mode=='reset' and start and slots[start]!=slots[start-1]:
            brain = agent.Memory(model,mode)
        updates = []
        for i in range(start,stop):
            h,table = brain.choose(x[i])
            if mode=='exact':
                h = SHIFTS.index(-SHIFTS[slots[i]])
                table = model.predict(x[i],mode)[h]
            side = int(read(i,h))
            updates.append((table,side))
            decisions.append((h,side,brain.prob.copy()))
        brain.observe(updates)
    a,side,prob = zip(*decisions,strict=True)
    return np.array(a),np.array(side),np.stack(prob)


def panel(tests,model,group,kind,sign):
    rows = np.where(tests[0]['group']==group)[0]
    launches = tests[0]['launch'][rows]
    seq = list(dict.fromkeys(launches))
    block = np.array([3*seq.index(k)//len(seq) for k in launches])
    schedule = {'fixed':[sign]*3,'back':[sign,-sign,sign],'neutral':[sign,-sign,0]}[kind]
    slots = np.array([SHIFTS.index(schedule[b]) for b in block])
    def read(i,h):
        return tests[slots[i]]['award'][rows[i],h]
    records = {}
    for mode in ROLES:
        a,side,belief = stream(model,mode,tests[0]['forecast'][rows],launches,block,slots,read)
        stable = np.array([tests[s]['outcome'][j,h].all() for s,j,h in zip(slots,rows,a,strict=True)])
        records[mode] = dict(actions=agent.STEPS[a].tolist(),award=side.tolist(),stable=stable.tolist(),
                             belief=belief.tolist())
    return dict(launch=launches.tolist(),block=block.tolist(),schedule=schedule,records=records)


def comparison(items,control,part=None):
    def values(key):
        parts = []
        for v in items:
            rows = v['records'][key]
            y = np.array(rows['award'])!=0
            ix = np.ones(len(y),bool) if part is None else np.array(v['block'])==part
            parts.append(np.column_stack((v['launch'],y,rows['stable'],rows['actions']))[ix])
        return np.concatenate(parts)
    main = values('full')
    ref = values(control)
    launch,y = main[:,0],main[:,1]
    net = y-ref[:,1]
    by = {str(i):int(net[launch==i].sum()) for i in set(launch)}
    return dict(legal=int(ref[:,1].sum()),stable=int(ref[:,2].sum()),
                corrections=int((ref[:,3]!=0).sum()),saved=launch[net>0].tolist(),lost=launch[net<0].tolist(),
                gain=int(net.sum()),margin=int(net.sum()-max(0,*by.values())),by_launch=by)


def summarize(items):
    scores = {}
    for k in ROLES:
        scores[k] = dict(**comparison(items,k),blocks=[comparison(items,k,j)['legal'] for j in range(3)],
                      first=sum(r['records'][k]['award'][0]!=0 for r in items),
                      five=sum(sum(t!=0 for t in r['records'][k]['award'][:5]) for r in items))
    return scores


def evaluate(tests,train):
    model = agent.Practice(train['forecast'],train['award'])
    schedules,summary = [],[]
    for g in (0,1):
        groups = {k:[panel(tests,model,g,k,s) for s in (-1,1)] for k in ('fixed','back','neutral')}
        groups['unchanged'] = [panel(tests,model,g,'fixed',0)]
        schedules.append(groups)
        summary.append({k:summarize(items) for k,items in groups.items()})
    fixed = [p['fixed'] for p in summary]
    carry = all(d[k]['margin']>0 and d['full']['stable']>=d[k]['stable'] for d in fixed for k in ('zero','frozen'))
    signs = [[comparison([s],'zero')['gain'] for s in g['fixed']] for g in schedules]
    carry &= all(min(p)>=0 for p in signs)
    faster = all(p['full']['five']>p['cold']['five'] for p in fixed)
    both = all(p[k]['margin']>0 for k in ('wins','faults') for p in fixed)
    retain = all(p[k]['full']['blocks'][-1]>=p[k]['reset']['blocks'][-1] for k in ('back','neutral') for p in summary)
    retain &= all(p['neutral']['full']['blocks'][-1]>=p['neutral']['zero']['blocks'][-1]-1 for p in summary)
    return dict(carry=carry,faster=faster,both=both,retain=retain,signs=signs,summary=summary,schedules=schedules)


def report():
    start = process_time()
    meta = prior.ROOT/'results.json'
    assert _read(meta)['advance']
    files = {meta,ROOT/'PROTOCOL.md',Path(__file__),Path(agent.__file__),Path(prior.__file__),Path(prior.job.__file__)}
    tests,train,_ = prior.load(files)
    return dict(**evaluate(tests,train),cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


def display(result):
    print({k:v for k,v in result.items() if k not in ('pins','summary','schedules')})
    for p in result['summary']:
        for k,s in p['fixed'].items():
            print(k,s['legal'],s['stable'],s['first'],s['five'],len(s['saved']),len(s['lost']),s['margin'],
                  p['back'][k]['blocks'],p['neutral'][k]['blocks'],p['unchanged'][k]['legal'],p['unchanged'][k]['corrections'])


if __name__=='__main__':
    result = report()
    _write(ROOT/'results.json',result)
    display(result)
