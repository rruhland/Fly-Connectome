"""CL230. Verify the 62 paired outcomes and score only chosen, delayed feedback."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import previous_ball_score as verified, credit_games as recorded, delayed_credit as learner
from .credit_games import ROOT,job,digest,_read,_write


def dataset():
    from scripts.experimental import tt1730_approach_history as opt
    old = job.ROOT/'results.json'
    prev = _read(old)
    assert all(digest(f)==v for f,v in prev['pins'].items())
    with recorded.context():
        inputs = job.load()
        z,rows,games,_,files = inputs
        files.update([old,Path(__file__),Path(opt.__file__)])
        files.update(Path(a.__file__) for a in (recorded,verified,learner,verified.audit,verified.audit.delivery))
        motor = job.motor.Motor()
        paths = job.prior.trial.bank(files,motor)
        new = {}
        cpu = 0.
        for block in range(3):
            points,cost = verified.study_block(block,inputs,paths)
            cpu += cost
            for r in rows[4*block:4*block+4]:
                if r['alt']:
                    i = r['row']
                    new[i] = verified.outcome(points[i],r['leg'],opt.flight)
    feedback = np.zeros((len(z['index']),2,2),int)
    feedback[:,:,0] = z['outcome'][:,:2,0]
    effects = []
    origin = {tuple(row['index']):row for row in prev['rows']}
    for i,(g,j,k) in enumerate(z['index']):
        if feedback[i,0,0]:
            base = origin[g,j,k]
            feedback[i,0,1] = base['old']['next']
            if base['rank']==1:
                assert i not in new
                new[i] = base['new']
        if feedback[i,1,0]:
            assert new[i]['current']
            feedback[i,1,1] = new[i]['next']
            effects.append(dict(index=i,**new[i]))
    assert set(new)==set(np.flatnonzero(feedback[:,1,0]))
    x = np.stack([learner.features(*args,motor.params) for args in zip(
        z['forecast'],z['meta'],z['commands'],strict=True)])
    return z,x,feedback,effects,cpu,files


def prior(x,y,train,role):
    state = learner.Estimate()
    for i in train:
        key = x[i,0]
        state.observe(key[:2] if role=='rank' else key,y[i,0])
    return state


def play(x,y,groups,train,test,role):
    agent = learner.Player(role,prior(x,y,train,role))
    def probes():
        picks = [agent.choose(x[i]) for i in train]
        return y[train,picks,0]
    before = probes()
    choices = []
    for t,i in enumerate(test):
        # Write only through t-2. Reset discards pending cross-game labels.
        if t>=2:
            old = test[t-2]
            if role=='unrelated' and (t==2 or groups[old]!=groups[test[t-3]]):
                agent.boundary()
            if role!='reset' or groups[old]==groups[i]:
                k = choices[t-2]
                agent.write(x[old,k],y[old,k])
        if role=='reset' and (not t or groups[test[t-1]]!=groups[i]):
            agent.boundary()
        choices.append(agent.choose(x[i]))
    return np.array(choices),before,probes()


def compare(y,base,groups):
    delta = (y-base).sum(1)
    return dict(add=np.flatnonzero((y[:,0]>base[:,0])).tolist(),loss=np.flatnonzero(y[:,0]<base[:,0]).tolist(),
        net=int(delta.sum()),margin=int(delta.sum()-max(0,max(delta[groups==g].sum() for g in np.unique(groups)))))


def grade(z,x,y,g):
    groups = z['index'][:,0]
    train = np.flatnonzero(groups//16!=g)
    test = np.flatnonzero(groups//16==g)
    assert set(groups[test]).isdisjoint(groups[train]) and set(z['launch'][test]).isdisjoint(z['launch'][train])
    stats,outputs = {},{}
    for role in learner.ROLES:
        choices,before,after = play(x,y,groups,train,test,role)
        outputs[role] = v = y[test,choices]
        stats[role] = dict(current=int(v[:,0].sum()),following=int(v[:,1].sum()),total=int(v.sum()),
            stable=int(z['outcome'][test,choices].all(1).sum()),first=v[0].tolist(),five=int(v[:5].sum()),
            picks=np.flatnonzero(choices).tolist(),retain=[int(before.sum()),int(after.sum())],
            retained_gain=int((after>before).sum()),retained_loss=int((after<before).sum()),
            vs_first=compare(v,outputs['first'],groups[test]))
    for role,v in outputs.items():
        stats[role]['vs_online'] = compare(outputs['online'],v,groups[test])
    oracle = y[test].sum(2).max(1)
    return dict(n=len(test),oracle=int(oracle.sum()),possible=int(sum(oracle>0)),players=stats)


def report():
    sys.setrecursionlimit(5000)
    start = process_time()
    z,x,y,observations,cpu,files = dataset()
    panels = [grade(z,x,y,g) for g in range(2)]
    def passes(p):
        s = p['players']
        return (s['online']['current']>=s['first']['current'] and s['immediate']['vs_online']['margin']>0 and
                all(s[k]['vs_online']['net']>0 for k in ('first','immediate','unrelated','frozen')))
    return dict(panels=panels,feedback=y.tolist(),effects=observations,passed=all(passes(p) for p in panels),
        faster=all(p['players']['online']['five']>p['players']['cold']['five'] for p in panels),
        both=all(p['players'][k]['vs_online']['net']>0 for k in ('wins','faults') for p in panels),
        cpu=cpu+process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['passed'],d['faster'],d['both'])
    for p in d['panels']:
        print(p['n'],p['oracle'],p['possible'])
        for k,v in p['players'].items():
            print(k,v['current'],v['following'],v['total'],v['five'],v['stable'],len(v['picks']),v['retain'],
                  len(v['vs_first']['add']),len(v['vs_first']['loss']),v['vs_online']['margin'])
