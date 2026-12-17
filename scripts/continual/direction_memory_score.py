"""CL394. Reconstruct issued rates and check every write against its factual prefix."""
from pathlib import Path
import numpy as np
from . import direction_memory_trials as work,optical_servo_score as timing
from .direction_memory_trials import ROOT,ROLES,job,learner,skill,digest,_read,_write


def summary(rows):
    awards = np.array([r['award'] for r in rows],bool)
    hit = np.array([r['hit'] for r in rows],bool)
    panel = np.array([r['panel'] for r in rows])
    n = np.array([r['n'] for r in rows])
    ids = np.array([r['launch'] for r in rows])
    def stats(i):
        w = awards[:,i,0]
        def contrast(role):
            a = awards[:,ROLES.index(role),0]
            return dict(saved=ids[w&~a].tolist(),lost=ids[~w&a].tolist())
        return dict(legal=int(w.sum()),stable=int(awards[:,i].all(1).sum()),hit=int(hit[:,i].sum()),
               curve=[int(w[k].sum()) for k in (n==0,n==1,(n>1)&(n<5),n>=5)],
               panels=[int(w[panel==p].sum()) for p in range(3)],
               zero=contrast('empty'),current=contrast('current'),omit=contrast('omit'))
    return {k:stats(i) for i,k in enumerate(ROLES)}


def assess(groups):
    def improves(k):
        return len(groups[0][k]['zero']['lost'])<=1 and all(g[k]['legal']>g['empty']['legal']
                  and g[k]['stable']>g['empty']['stable'] for g in groups[1:])
    def total(k):
        return sum(g[k]['legal'] for g in groups[1:])
    carry = improves('carry') and all(g['carry']['legal']>=g['empty']['legal']+4 and
            g['carry']['legal']>=g['current']['legal']+2 for g in groups[1:]) and (
            total('carry')>max(total('prior'),total('recent')))
    return dict(carry=carry,current=improves('current'),trained=carry and total('carry')>total('simple'),
                authority=all(g['exact']['legal']>g['empty']['legal'] for g in groups[1:]))


def verify(rows,prior,body,player,arm,truth):
    records = []
    for r,v in zip(rows,prior,strict=True):
        assert all(r[k]==v[k] for k in ('panel','launch','n'))
        if r['n']==0:
            data = {k:[] for k in ROLES}
        f = learner.ROLES.index('frozen')
        assert v['award'][f]==r['award'][0] and v['hit'][f]==r['hit'][0]
        q = np.array(v['enc'][f][:7])
        prefix = np.array(v['issued'][f][:6])
        ref = np.array(v['h']['ref'][:5])
        learned,simple = [skill.sense(body,player.limits,ref,prefix,q,b) for b in (False,True)]
        goal = learner.target(player,arm,v['h'],(-1,1)[v['n']%2])
        for i,k in enumerate(ROLES):
            selected = data[k]
            if k in ('empty','current'):
                selected = []
            if k=='recent':
                selected = selected[-1:]
            if k=='omit':
                selected = selected[:-1]
            lesson = simple if k=='simple' else learned
            if k not in ('empty','prior'):
                selected = selected+[lesson]
            if k=='exact':
                matrix = truth
            else:
                gram = sum((np.outer(x,x) for x,y in selected),.10*np.eye(5))
                product = sum((np.outer(x,y) for x,y in selected),np.zeros((5,5)))
                mat = np.eye(5)+(-1 if k=='reverse' else 1)*np.linalg.solve(gram,product).T
                u,s,b = np.linalg.svd(mat)
                matrix = u@b if k=='polar' else (u*np.clip(s,.75,1.3))@b
            np.testing.assert_allclose(matrix,r['maps'][i],atol=1.e-10,rtol=0.)
            cmd = skill.revise(player.limits,ref,goal,prefix,np.array(r['maps'][i]))
            np.testing.assert_array_equal(cmd,r['issued'][i])
            np.testing.assert_array_equal(cmd[:6],prefix)
            won = r['award'][i][0]
            if k not in ('wins','faults') or (k=='wins')==won:
                data[k].append(lesson)
        # Grader only. The learner never receives the delivered rates.
        actual = (np.clip(prefix@truth.T,-.8,.8)-prefix).mean(0)
        records.append(dict(launch=r['launch'],actual=actual.tolist(),estimate=learned[1].tolist(),
                            simple=simple[1].tolist()))
    return records


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),Path(timing.__file__)}
    arm = body.Arm()
    player = job.motor.Motor(False)
    groups,errors,ns = [],[],[]
    cpu = branches = 0
    for slot in range(3):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        model,base = work.load(slot,files)
        cpu += d['cpu']
        rows = d['rows']
        errors.append(verify(rows,base,model,player,arm,job.interface((0,1,-1)[slot])))
        groups.append(summary(rows))
        ns.extend(r['ns'][ROLES.index('carry')] for r in rows)
        branches += sum(r['branches'] for r in rows)
    rms = [{k:float(np.sqrt(np.mean(np.stack([np.subtract(r['actual'],r.get(k,0.)) for r in rows])**2)))
           for k in ('zero','estimate','simple')} for rows in errors]
    return dict(cpu=cpu,branches=branches,groups=groups,rms=rms,errors=errors,latency=timing.latency(ns),
        passed=assess(groups),pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json.gz',d)
    for k in ROLES:
        print(k,[(v[k]['legal'],v[k]['stable'],len(v[k]['zero']['lost']),v[k]['curve']) for v in d['groups']])
    print(d['passed'],d['latency'],d['rms'],d['cpu'],d['branches'])
