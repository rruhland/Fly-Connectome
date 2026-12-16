"""CL305. Reissue teacher interventions and grade paired landing outcomes."""
from pathlib import Path
import numpy as np
from . import steering_time_trials as trials
from .steering_time_trials import ROOT,policy,OPTIONS,m,base,skill,drop,flight,digest,_read,_write


def summary(rows):
    signs = np.array([-1,1])
    labels = np.array([[t['sides'] for t in r['trials']] for r in rows]).reshape(len(rows),-1,2,3)
    hits = np.array([[t['hit'] for t in r['trials']] for r in rows]).reshape(len(rows),-1,2)
    targets = labels==signs[:,None]
    won,paid = targets[:,:,:,0],labels[:,:,:,0]!=0
    out = {}
    for j,k in enumerate(policy.ROLES):
        out[k] = dict(legal=int(paid[:,j].sum()),target=int(won[:,j].sum()),
            both=int(won[:,j].all(1).sum()),hits=int(hits[:,j].sum()),
            stable=int(targets[:,j].all(2).sum()),gain=int((won[:,j]&~won[:,-1]).sum()),
            loss=int((~won[:,j]&won[:,-1]).sum()),rescued=int((paid[:,j]&~paid[:,-1]).sum()),
            displaced=int((~paid[:,j]&paid[:,-1]).sum()))
    return out


def gates(total,panels):
    ref = total['original']
    passes = [k for k,v in total.items() if v['legal']>=.9*ref['legal'] and
              v['target']>=ref['target']+8 and v['stable']>=ref['stable']+6 and
              all(p[k]['target']>p['original']['target'] for p in panels)]
    early,learned = [],[]
    for goal in (*policy.GOALS,'twist'):
        a,b = (total[f'{t}_{goal}'] for t in ('early','late'))
        if a['target']>=b['target']+6 and a['legal']>=b['legal']:
            early.append(goal)
    for t in ('terminal','early','late'):
        a,b = f'{t}_learned',f'{t}_gravity'
        delta = [p[a]['target']-p[b]['target'] for p in panels]
        if min(delta)>=0 and sum(x>0 for x in delta)>=2 and sum(delta)>=4 and total[a]['legal']>=total[b]['legal']:
            learned.append(t)
    return dict(advance=passes,early=early,learned=learned)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    arm,player = body.Arm(),base.motor.Motor(False)
    stride,lo,hi = player.limits[:,:5]
    rows = []
    cpu = 0.
    files = {Path(__file__)}
    differences = {g:[] for g in (*policy.GOALS,'twist')}
    goals = _read(flight.ROOT/'results.json')['queries']
    for slot in range(4):
        offset = drop.learn(arm,slot)[0]['all']
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(p)==v for p,v in d['pins'].items())
        cpu += d['cpu']
        previous = _read(m.ROOT/f'case-{slot}.json.gz')['rows']
        for r,old in zip(d['rows'],previous,strict=True):
            assert (r['launch'],r['panel'])==(old['launch'],old['panel'])
            h = old['h']
            setup = m.setup(player,h)
            targets = {v['sign']:v['goals'] for v in goals if v['launch']==r['launch']}
            u,requests = policy.alternatives(arm,player,h,offset,targets,setup)
            paths = {}
            for i,((k,s),trial) in enumerate(zip(OPTIONS,r['trials'],strict=True)):
                assert (k,s)==(trial['key'],trial['sign'])
                ref = np.array(h['ref'][:5])
                refs = []
                hist = {tick:(np.array(q),np.array(x)) for tick,q,x in trial['history']}
                for tick in range(len(u[i])):
                    if tick in hist:
                        q,x = hist[tick]
                        np.testing.assert_allclose(ref,x,rtol=0,atol=1.e-10)
                        u[i,tick] = skill.command(arm,q,x,stride,requests[i],offset)
                    ref = np.clip(ref+u[i,tick]*stride,lo,hi)
                    refs.append(ref)
                assert abs(u[i]).max()<=.80000001
                np.testing.assert_array_equal(u[i],trial['u'])
                paths[k,s] = np.stack(refs)
            for g in differences:
                for s in (-1,1):
                    i = min(r['start']+4,45)
                    gap = abs(paths['early_'+g,s]-paths['late_'+g,s])
                    differences[g].append(float(gap[i].max()))
            rows.append(r)
    total = summary(rows)
    panels = [summary([r for r in rows if r['panel']==i]) for i in range(3)]
    lag = {g:dict(behind=int(np.sum(np.array(v)>1.e-8)),max=float(max(v))) for g,v in differences.items()}
    return dict(stats=total,panels=panels,criteria=gates(total,panels),lag=lag,cpu=cpu,
                branches=sum(r['branches'] for r in rows),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['cpu'],r['criteria'],r['branches'],r['lag'])
    for k,v in r['stats'].items():
        print(k,*v.values(),[p[k]['target'] for p in r['panels']])
