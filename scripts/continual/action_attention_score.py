"""CL388. Matched interventions in repeated, unannounced settings."""
from itertools import permutations
from pathlib import Path
from time import process_time,perf_counter_ns
import numpy as np
from . import action_attention as agent, context_score as appearance, drive_transfer_score as motor
from .optical_servo_score import latency
from .tool_repeat import digest,_read,_write

ROOT = Path('artifacts/cl388_action_attention')
ROLES = ('soft','hard','pooled','last','reset','wins','faults','reverse')


def datasets(files):
    tests,training,_ = appearance.cohort.load(files)
    area = np.stack([np.unpackbits(t['mask'],axis=-1).sum((1,2)) for t in tests],axis=1)
    assert area.min()>0
    practice = appearance.agent.motor.Practice(training['forecast'],training['award'])
    def visual(i,s):
        def read(j,h):
            return int(tests[s[j]]['award'][i[j],h])
        return appearance.play(practice,'full',tests[0]['forecast'][i],tests[0]['launch'][i],area[i,s],read)[0]
    yield 'mount',tests[0]['group'],tests[0]['launch'],np.log(area[:,:,None])/.05,np.stack(
          [t['outcome'] for t in tests],axis=1),visual

    d,b,limits,_ = motor.load(files)
    train,_ = motor.observer.load(files)
    assert set(train['launch']).isdisjoint(b['launch'][103:])
    a,_ = motor.classify(motor.observer.fit(train)['full'],d,limits)
    _,errors = motor.classify(None,d,limits)
    keys = 5.*np.sqrt(errors/np.maximum(1.e-12,errors.sum(2,keepdims=True)))
    slots = [0,1,5]
    assert [motor.trial.BODIES[k] for k in slots]==[(1.,0),(.70,0),(.8,2)]
    assert np.isin(a,[0,4,5,6]).all()
    specialist = np.maximum(0,a[:,slots]-3)
    yield 'drive',b['group'][103:],b['launch'][103:],keys[:,slots],d['outcome'][:,slots],lambda i,s:specialist[i,s]


def play(keys,launch,role,width,read,timing):
    model = agent.Attention(width,role)
    actions = []
    bounds = np.r_[0,np.nonzero(np.diff(launch))[0]+1,len(launch)]
    assert len(bounds)==len(set(launch))+1
    for group,(start,stop) in enumerate(zip(bounds,bounds[1:])):
        if role=='reset' and group%2==0:
            model = agent.Attention(width,role)
        begin = perf_counter_ns()
        pending = [(keys[i],model.choose(keys[i])) for i in range(start,stop)]
        mid = perf_counter_ns()
        batch = [(x,k,bool(read(i,k))) for i,(x,k) in enumerate(pending,start)]
        end = perf_counter_ns()
        model.update(batch)
        timing.append(mid-begin+perf_counter_ns()-end)
        actions.extend(k for _,k in pending)
    return np.array(actions)


def experiment(index,launch,keys,awards,specialist,order,timing):
    launches = launch[index]
    ids = list(dict.fromkeys(launches))
    phase = np.array([ids.index(x)//2 for x in launches])
    slots = np.array(order)[phase%3]
    x = keys[index,slots]
    y = awards[index,slots].astype(bool)
    width = y.shape[1]
    actions = {k:play(x,launches,k,width,lambda i,h:y[i,h,0],timing if k=='soft' else []) for k in ROLES}
    actions['specialist'] = specialist(index,slots)
    actions.update({f'fixed{a}':np.full(len(x),a) for a in range(width)})
    actions['ceiling'] = np.argmax(y[:,:,0].astype(int)+y.all(2),axis=1)
    selected = {k:y[np.arange(len(x)),a] for k,a in actions.items()}
    return dict(order=order,launch=launches.tolist(),phase=phase.tolist(),actions={k:v.tolist() for k,v in actions.items()},
                legal={k:v[:,0].tolist() for k,v in selected.items()},stable={k:v.all(1).tolist() for k,v in selected.items()})


def summarize(runs):
    phase = np.asarray(runs[0]['phase'])
    def score(k):
        win = np.asarray([r['legal'][k] for r in runs])
        stable = np.asarray([r['stable'][k] for r in runs])
        assert not (stable&~win).any()
        def sums(mask):
            return [float(a[:,mask].sum(1).mean()) for a in (win,stable)]
        def pair(name):
            other = np.asarray([r['legal'][name] for r in runs])
            return [float(a.sum(1).mean()) for a in (win&~other,~win&other)]
        return dict(total=sums(phase>=0),revisit=sums(phase>=3),
             curve=[sums(phase==i) for i in range(phase[-1]+1)],zero=pair('fixed0'),reset=pair('reset'))
    return {k:score(k) for k in runs[0]['legal']}


def judge(groups):
    def ahead(g,vs):
        return g['soft']['revisit'][0]>g[vs]['revisit'][0]
    base = all(all(ahead(g,k) for k in ('fixed0','reset','pooled','last'))
          and g['soft']['revisit'][1]>=g['fixed0']['revisit'][1]
          and g['soft']['total'][0]>max(v['total'][0] for k,v in g.items() if k.startswith('fixed')) for g in groups)
    return dict(base=base,soft=base and all(ahead(g,'hard') for g in groups),
               joint=base and all(ahead(g,k) for g in groups for k in ('wins','faults')))


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    files.update(Path(m.__file__) for m in (agent,appearance,appearance.agent,appearance.agent.motor,
       appearance.cohort,motor,motor.trial,motor.observer,motor.skill,motor.skill.dynamics))
    out = {}
    timing = []
    for name,groups,launch,keys,y,fn in datasets(files):
        assert set(launch[groups==0]).isdisjoint(launch[groups==1])
        runs = [[experiment(np.flatnonzero(groups==g),launch,keys,y,fn,p,timing)
                 for p in permutations(range(3))] for g in (0,1)]
        stats = [summarize(r) for r in runs]
        out[name] = dict(runs=runs,stats=stats,passed=judge(stats))
    return dict(data=out,ms_per_launch=latency(timing),cpu=process_time()-start,
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json.gz',d)
    for name,result in d['data'].items():
        print(name,result['passed'])
        for k in result['stats'][0]:
            print(k,[[round(a,2) for a in v[k]['total']+v[k]['revisit']] for v in result['stats']])
    print(d['ms_per_launch'],d['cpu'])
