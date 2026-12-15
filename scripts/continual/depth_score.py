"""CL265. Verify public actions before playing a depth-specific goal sequence."""
from pathlib import Path
from time import process_time
import numpy as np
from . import depth_transfer as learner,range_trials as job
from .range_trials import ROOT as SOURCE,ctrl,digest,_read,_write,motor,cap,capture

ROOT = Path('artifacts/cl265_depth_transfer')


def load(files):
    from scripts.experimental import tt1065_rotary_transfer as body
    files.update([Path(body.__file__),body.MODEL,motor.BANK])
    files.update(Path(m.__file__) for m in (job,ctrl,learner,cap,capture,motor,motor.prior,motor.cam,motor.path))
    arm = body.Arm()
    player = motor.Motor(False)
    inputs = [[],[]]
    for group,_,g in capture.games(files):
        for p in g['points']:
            for k,w in enumerate(p['windows'][1:],1):
                t,h = cap.index(p,k)
                _,_,f = player.choose(h['x'],h['q'],h['ref'])
                j,u = ctrl.tapes(player.params,f,h,arm,32+w['t']-t)
                inputs[group].append((p['card']['id'],k,j,f,u,learner.key(player.params,j,f)))
    panels = []
    for i in range(2):
        meta = SOURCE/f'trial-{i}.json'
        files.update([meta,meta.with_suffix('.npz')])
        assert all(digest(k)==v for k,v in _read(meta)['pins'].items())
        with np.load(meta.with_suffix('.npz')) as data:
            d = {k:data[k][data['mode']==0] for k in data.files}
        assert len(inputs[i])==len(d['launch'])
        for n,(launch,k,j,f,u,x) in enumerate(inputs[i]):
            assert (launch,k,j)==tuple(d[a][n] for a in ('launch','leg','source'))
            np.testing.assert_array_equal(f,d['forecast'][n])
            np.testing.assert_array_equal(u,d['commands'][n,:,:u.shape[1]])
        y = d['award'][:,:,0]
        depth = d['landing'][:,:,1]
        assert (depth[y]>0.).all() and (depth[y]<1.40).all()
        panels.append(dict(launch=d['launch'],x=np.stack([r[-1] for r in inputs[i]]),
                    labels=np.where(y,1+(depth>=.685).astype(int),0),stable=d['award'].all(2)))
    assert not set(panels[0]['launch'])&set(panels[1]['launch'])
    return panels


def practice(data,role):
    brain = learner.Memory(role)
    if role not in ('cold','original'):
        order = np.arange(len(data['x']))
        if role=='permuted':
            order = np.random.default_rng(265).permutation(order)
        for x,y in zip(data['x'],data['labels'][order],strict=True):
            for j,v in enumerate(y):
                brain.write(x,j,v)
    return brain


def forecast(train,test,role):
    m = practice(train,role)
    q = np.stack([m.distribution(x) for x in test['x']])
    y = np.eye(3)[test['labels']]
    return dict(logloss=float(-np.mean(np.sum(y*np.log(q),axis=2))),
                brier=float(np.mean(np.sum((y-q)**2,axis=2))),
                accuracy=float(np.mean(q.argmax(2)==test['labels'])))


def blocks(ids):
    names = list(dict.fromkeys(ids))
    j = np.array([names.index(i) for i in ids])
    assert np.all(np.diff(j)>=0)
    n = round(len(names)/4)
    return np.where(j<n,0,np.where(j>=len(names)-n,2,1))


def run(brain,other,role,features,goals,read):
    decisions = []
    for i,(x,goal) in enumerate(zip(features,goals,strict=True)):
        if role=='clear' and i and goal!=goals[i-1]:
            brain = learner.Memory(role)
        m = other if role in ('independent','copies') and goal!=goals[0] else brain
        j = m.choose(x,goal)
        decisions.append(j)
        legal,target = read(i,j)
        m.observe(x,j,goal,legal,target)
    return np.array(decisions)


def score(choices,test,goals,group):
    actual = test['labels'][np.arange(len(goals)),choices]
    stable = test['stable'][np.arange(len(goals)),choices]
    base = test['labels'][:,0]
    paid = actual>0
    on = actual==goals
    def part(ii):
        def count(v):
            return int(v[ii].sum())
        return dict(legal=count(paid),target=count(on),points=count(paid)+count(on),stable=count(stable),
                    gained=count(on&(base!=goals)),lost=count(~on&(base==goals)),
                    saved=count(paid&(base==0)),displaced=count(~paid&(base!=0)))
    stages = []
    for j in range(3):
        ids = np.flatnonzero(group==j)
        stages.append(dict(n=len(ids),all=part(ids),first=part(ids[:1]),five=part(ids[:5])))
    return dict(total=part(slice(None)),stages=stages,choices=choices.tolist())


def evaluate(train,test):
    losses = {k:forecast(train,test,k) for k in ('online','global','nearest','permuted')}
    b = blocks(test['launch'])
    runs = {k:[] for k in (*learner.ROLES,'ceiling','goal_constant')}
    for first in (1,2):
        goals = np.where(b==1,3-first,first)
        def read(i,j):
            v = test['labels'][i,j]
            return bool(v),bool(v==goals[i])
        value = (test['labels']>0).astype(int)+(test['labels']==goals[:,None])
        for role in runs:
            if role=='ceiling':
                actions = value.argmax(1)
            elif role=='goal_constant':
                actions = np.array([value[goals==g].sum(0).argmax() for g in goals])
            else:
                prior = practice(train,role)
                other = practice(train,role) if role=='copies' else learner.Memory(role)
                actions = run(prior,other,role,test['x'],goals,read)
            runs[role].append(score(actions,test,goals,b))
    summary = {}
    for k,results in runs.items():
        summary[k] = {name:sum(r['total'][name] for r in results)/2 for name in results[0]['total']}
        summary[k]['early'] = [sum(r['stages'][j]['five']['target'] for r in results)/2 for j in range(3)]
    a = summary['online']
    primary = (losses['online']['logloss']<min(losses[x]['logloss'] for x in ('global','permuted'))
               and a['points']>summary['global']['points'])
    return dict(n=len(b),launches=len(set(test['launch'])),losses=losses,summary=summary,runs=runs,
                primary=primary,transfer=a['early'][1]>max(summary[k]['early'][1] for k in ('independent','cold')),
                learning=a['points']>max(summary[k]['points'] for k in ('frozen','wins','faults')))


def report():
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    a,b = load(files)
    panels = [evaluate(b,a),evaluate(a,b)]
    return dict(panels=panels,advance=all(p['primary'] for p in panels),
                 learning=all(p['learning'] for p in panels),transfer=all(p['transfer'] for p in panels),
                 pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    start = process_time()
    data = report()
    _write(ROOT/'results.json',dict(data,cpu=process_time()-start))
    print(data['advance'],data['learning'],data['transfer'],process_time()-start)
    for p in data['panels']:
        print(p['n'],{k:round(v['logloss'],4) for k,v in p['losses'].items()})
        for k,v in p['summary'].items():
            print(k,v['points'],v['target'],v['legal'],v['early'])
