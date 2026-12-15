"""CL248. Feedback is batched by launch. No switch or mount index reaches the policy."""
from pathlib import Path
from time import process_time
import numpy as np
from . import tool_repeat as cohort,context_recall as agent
from .tool_repeat import score,SHIFTS,digest,_read,_write

ROOT = Path('artifacts/cl248_context_recall')
ROLES = ('plain','last','alarm','short_alarm','forget','cold','wins','faults','full')


def play(model,role,x,launch,areas,read):
    player = agent.Player(model,role)
    actions,alarms,keys = [],[],[]
    refs = []
    for i,(features,area) in enumerate(zip(x,areas,strict=True)):
        h,table = player.choose(features,area)
        if all(player.active is not r for r in refs):
            refs.append(player.active)
        keys.append(next(j for j,r in enumerate(refs) if r is player.active))
        actions.append(h)
        player.record(h,table,read(i,h))
        if i==len(x)-1 or launch[i]!=launch[i+1]:
            if player.finish():
                alarms.append(int(launch[i]))
    return np.array(actions),keys,alarms


def scenario(tests,area,model,g,row,rng):
    ids = np.where(tests[0]['group']==g)[0]
    launch = tests[0]['launch'][ids]
    np.testing.assert_array_equal(row['launch'],launch)
    slots = np.array([SHIFTS.index(row['schedule'][b]) for b in row['block']])
    def read(i,h):
        return int(tests[slots[i]]['award'][ids[i],h])
    def run(mode,s):
        a,keys,alarms = play(model,mode,tests[0]['forecast'][ids],launch,area[s,ids],read)
        return dict(actions=agent.motor.STEPS[a].tolist(),award=[read(i,h) for i,h in enumerate(a)],
               stable=[bool(tests[k]['outcome'][j,h].all()) for j,k,h in zip(ids,slots,a,strict=True)],
               keys=keys,alarms=alarms)
    records = {k:run(k,slots) for k in ROLES}
    for k,old in [('plain','full'),('last','last')]:
        for key in ('actions','award','stable'):
            assert records[k][key]==row['records'][old][key]
    for k in ('reset','zero'):
        records[k] = row['records'][k]
    for j in range(32):
        fake = {key:rng.integers(3) for key in dict.fromkeys(launch)}
        records['random'+str(j)] = run('full',np.array([fake[v] for v in launch]))
    return dict(row,records=records)


def summarize(items):
    result = {}
    for k in items[0]['records']:
        row = score.comparison(items,k,2)
        row['blocks'] = [score.comparison(items,k,b)['legal'] for b in range(3)]
        first,five,switches = 0,0,0
        for s in items:
            v = s['records'][k]
            y = np.array(v['award'])[np.array(s['block'])==2]!=0
            first += int(y[0])
            five += int(y[:5].sum())
            if 'keys' in v:
                switches += int(np.count_nonzero(np.diff(v['keys'])))
        row.update(first=first,five=five,switches=switches)
        result[k] = row
    return result


def evaluate(tests,train,source):
    area = np.stack([np.unpackbits(t['mask'],axis=-1).sum((1,2)).astype(int) for t in tests])
    model = agent.motor.Practice(train['forecast'],train['award'])
    rng = np.random.default_rng(248)
    schedules = [{name:[scenario(tests,area,model,g,s,rng) for s in items] for name,items in group.items()}
                 for g,group in enumerate(source)]
    summary = [{name:summarize(items) for name,items in group.items()} for group in schedules]
    retain = all(p['back'][k]['margin']>0 and p['back']['full']['stable']>=p['back'][k]['stable']
                for p in summary for k in ('reset','forget'))
    retain &= all(p['neutral']['reset']['gain']>=-1 for p in summary)
    both = all(p['back'][k]['gain']>0 for p in summary for k in ('wins','faults'))
    return dict(retain=retain,both=both,summary=summary,schedules=schedules)


def report():
    start = process_time()
    meta = cohort.ROOT/'results.json'
    files = {meta,ROOT/'PROTOCOL.md',Path(__file__),Path(agent.__file__),Path(cohort.__file__),
             Path(score.__file__),Path(agent.motor.__file__)}
    ref = _read(meta)
    assert all(digest(k)==v for k,v in ref['pins'].items())
    tests,train,_ = cohort.load(files)
    return dict(**evaluate(tests,train,ref['schedules']),cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


def display(result):
    print({k:v for k,v in result.items() if k not in ('pins','schedules','summary')})
    for p in result['summary']:
        for k in (*ROLES,'reset','zero'):
            s = p['back'][k]
            print(k,s['blocks'],s['stable'],s['first'],s['five'],s['margin'],s['switches'],
                p['neutral'][k]['blocks'][-1],sum(p['fixed'][k]['blocks']),p['fixed'][k]['switches'],
                sum(p['unchanged'][k]['blocks']))
        print('random',np.percentile([p['back']['random'+str(j)]['legal'] for j in range(32)],[0,50,100]))


if __name__=='__main__':
    result = report()
    _write(ROOT/'results.json',result)
    display(result)
