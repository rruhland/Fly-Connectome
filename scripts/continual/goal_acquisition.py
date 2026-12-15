"""CL130. Separate feedback in practice, use on unseen inputs and goal retention."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import goal_response as g
from .goal_response import source as s, PRACTICE,MOVES,_read,_write,digest

ROOT = Path('artifacts/cl130_goal_acquisition')
STOPS = (0,5,15,30,60,87)
SETS = dict(later=np.arange(148,203),rapid=np.arange(61))
ROLES = ('all','legal','illegal','plain','shuffle','simple')


def train(x,y,ids,plan,role,labels,first=1):
    model = g.Response()
    for i,j,k in zip(ids,plan,labels,strict=True):
        outcome = y[ids[k],plan[k]]
        if role=='legal' and not outcome or role=='illegal' and outcome:
            continue
        model.observe((x[0][i,j],x[1][i,j]),first,bool(outcome),outcome==first)
    return model


def probe(model,x,ids,side):
    legal = np.clip(.5+x[0][ids]@np.linalg.solve(model.a[0],model.b[0]),0.,1.)
    aim = np.clip(x[1][ids]@np.linalg.solve(model.a[1],model.b[1]),-1.,1.)
    return (legal*(1.5+.5*aim*side)).argmax(1)


def measure(y,goals,ids,choices):
    selected = y[ids,choices]
    return selected!=0,selected==goals


def curve(x,y,launch,plans):
    rng = np.random.default_rng(130)
    simple = tuple(v.copy() for v in x)
    simple[0][:,:,3:] = 0.
    simple[1][:,:,2:] = 0.
    out = {k:{} for k in SETS}
    for n in STOPS:
        order = [rng.permutation(n) for _ in plans]
        per = {}
        for role in ROLES:
            design = simple if role=='plain' else x
            models = [train(design,y,PRACTICE[:n],plan[:n],role,alt if role=='shuffle' else np.arange(n))
                      for plan,alt in zip(plans,order,strict=True)]
            per[role] = {}
            for name,ids in SETS.items():
                goals = np.array([-1,1])[:,None]
                choices = np.array([[probe(m,design,ids,side) if role!='simple'
                               else np.full(len(ids),MOVES.index(-side)) for side in (-1,1)] for m in models])
                per[role][name] = measure(y,goals,ids,choices)
        for name,ids in SETS.items():
            row = {}
            legal,hit = per['all'][name]
            for role in ROLES:
                a,b = per[role][name]
                delta = hit.astype(float)-b
                row[role] = dict(legal=float(a.sum(-1).mean()),target=float(b.sum(-1).mean()),
                    gained=float((hit&~b).sum(-1).mean()),lost=float((~hit&b).sum(-1).mean()),
                    worst_omit=min(float(delta[:,:,launch[ids]!=v].sum(-1).mean()) for v in set(launch[ids])))
            out[name][str(n)] = row
    return out


def switch(x,y,ids,other,first,block,plan,n):
    model = train(x,y,PRACTICE[:n],plan[:n],'all',np.arange(n),first)
    goals = np.where(block==1,first,-first)
    frozen = np.array([model.choose((x[0][i],x[1][i]),goal) for i,goal in zip(ids,goals,strict=True)])
    checkpoints = [probe(model,x,other,first)]
    actions = []
    for phase in range(3):
        for pos in np.flatnonzero(block==phase):
            i,goal = ids[pos],goals[pos]
            j = model.choose((x[0][i],x[1][i]),goal)
            actions.append(j)
            result = y[i,j]
            model.observe((x[0][i,j],x[1][i,j]),goal,bool(result),result==goal)
        checkpoints.append(probe(model,x,other,first))
    return np.stack([actions,frozen]),np.stack(checkpoints)


def play(x,y,launch,plans,old,key,n):
    ids = SETS[key]
    other = SETS['rapid' if key=='later' else 'later']
    block = s.schedule(launch[ids])
    games,tests = [],[]
    for k,first in enumerate((-1,1)):
        plays,checks = zip(*(switch(x,y,ids,other,first,block,p,n) for p in plans),strict=True)
        if n==87:
            for j,role in enumerate(('shared','frozen')):
                np.testing.assert_array_equal(np.array(plays)[:,j],old['orders'][k][role]['actions'])
        games.append(plays)
        tests.append(checks)
    sign = np.array([-1,1])[:,None,None,None]
    legal,targets = measure(y,np.where(block==1,sign,-sign),ids,np.array(games))
    won,hit = measure(y,sign,other,np.array(tests))
    def count(value):
        return value.sum(-1).mean((0,1)).tolist()
    return dict(legal=count(legal),target=count(targets),probe_legal=count(won),probe_target=count(hit),
            loss=count(hit[:,:,:1]&~hit),gain=count(~hit[:,:,:1]&hit),
            survival=float((hit[:,:,0]&hit[:,:,-1]).sum()/hit[:,:,0].sum()),
            lost_by_probe=(hit[:,:,0]&~hit[:,:,-1]).sum(1).tolist(),
            gained_by_probe=(~hit[:,:,0]&hit[:,:,-1]).sum(1).tolist())


def report():
    sys.setrecursionlimit(max(5000,sys.getrecursionlimit()))
    from scripts.experimental import tt1730_approach_history as opt
    start = process_time()
    d,_,files = s.load()
    earlier,original = g.ROOT/'results.json',s.ROOT/'results.json'
    old = _read(earlier)
    assert all(digest(k)==v for k,v in old['pins'].items())
    plans = np.array(_read(original)['plans'])
    files.update([Path(__file__),ROOT/'PROTOCOL.md',earlier,original,Path(g.__file__),Path(s.__file__),
                  s.job.p.base.DATA,Path(opt.__file__)])
    with np.load(s.job.p.base.DATA) as f:
        x = g.design(np.stack([opt.flight(z) for z in f['onset']]))
    y,launch = d['sides'][:,0],d['launch']
    assert sum(len(set(launch[ids])) for ids in (PRACTICE,*SETS.values()))==len(set(launch))
    results = curve(x,y,launch,plans)
    for name,row in results.items():
        full = row['87']
        base = full['all']
        feedback = all(base['target']>=full[k]['target']+2 for k in ('legal','illegal','shuffle'))
        row['practice'] = feedback and base['legal']>=row['0']['all']['legal']-1 and full['simple']['worst_omit']>0
        for n in (5,87):
            row[f'after{n}'] = play(x,y,launch,plans,old['panels'][name],name,n)
        short,final = row['after5'],row['after87']
        row['online'] = short['target'][0]>=short['target'][1]+2 and short['legal'][0]>=short['legal'][1]
        row['retention'] = final['survival']>=.90 and all(final[k][-1]>=final[k][0]-1
                                                         for k in ('probe_target','probe_legal'))
    return dict(panels=results,cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print(out['cpu'])
    for name,row in out['panels'].items():
        print(name,row['practice'],row['online'],row['retention'])
        for n in STOPS:
            print(n,[(k,round(r['target'],2),round(r['legal'],2)) for k,r in row[str(n)].items()])
        print(row['87']['simple'])
        for n in (5,87):
            print({k:v for k,v in row[f'after{n}'].items() if 'by_probe' not in k})
