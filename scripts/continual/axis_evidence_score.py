"""CL395. Check prefix inference, all event masks and changed game outcomes."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import direction_memory_score as old
from .axis_evidence_trials import ROOT,agent,job,digest,_read,_write
from .axis_evidence import ROLES

def verify(rows,prior,trained,player,arm,truth):
    lessons = []
    for r,v in zip(rows,prior,strict=True):
        assert all(r[k]==v[k] for k in ('panel','launch','n'))
        if r['n']==0:
            prior_evidence = {k:[] for k in ROLES}
        f = job.learner.ROLES.index('frozen')
        assert v['award'][f]==r['award'][0] and v['hit'][f]==r['hit'][0]
        q = np.array(v['enc'][f][:7])
        prefix = np.array(v['issued'][f][:6])
        ref = np.array(v['h']['ref'][:5])
        E = [agent.sense(trained,player.limits,ref,prefix,q,b) for b in (False,True)]
        goal = job.learner.target(player,arm,v['h'],(-1,1)[v['n']%2])
        for i,k in enumerate(ROLES):
            selected = prior_evidence[k]
            if k in ('empty','current'):
                selected = []
            if k=='recent':
                selected = selected[-1:]
            if k=='omit':
                selected = selected[:-1]
            current = E[int(k=='simple')]
            if k not in ('prior','empty'):
                selected = selected+[current]
            p = agent.PRIOR
            for evidence in selected:
                p = agent.update(p,evidence)
            target = truth if k=='exact' else agent.matrix(p,k=='reverse')
            np.testing.assert_allclose(target,r['maps'][i],atol=1.e-12,rtol=0.)
            issued = agent.revise(player.limits,ref,goal,prefix,np.array(r['maps'][i]))
            np.testing.assert_array_equal(issued,r['issued'][i])
            np.testing.assert_array_equal(prefix,issued[:6])
            win = r['award'][i][0]
            if k not in ('wins','faults') or (k=='wins')==win:
                prior_evidence[k].append(current)
        def error(k):
            return float(np.linalg.norm(np.array(r['maps'][ROLES.index(k)])-truth))
        lessons.append(dict(launch=r['launch'],error={k:error(k) for k in ROLES}))
    return lessons


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    reference = old.ROOT/'results.json.gz'
    files = {Path(__file__),Path(old.__file__),Path(old.timing.__file__),reference}
    arm,player = body.Arm(),job.motor.Motor(False)
    groups,errors,ns = [],[],[]
    cpu = branches = 0
    for slot in range(3):
        path = ROOT/f'case-{slot}.json.gz'
        base = old.ROOT/path.name
        files.update((path,base))
        d = _read(path)
        cpu += d['cpu']
        assert all(digest(k)==v for k,v in d['pins'].items())
        model,prior = job.load(slot,files)
        rows = d['rows']
        refdata = _read(base)
        for r,v in zip(rows,refdata['rows'],strict=True):
            for k in ('empty','exact'):
                for key in ('award','hit','issued'):
                    assert r[key][ROLES.index(k)]==v[key][old.ROLES.index(k)]
        errors.append(verify(rows,prior,model,player,arm,job.job.interface((0,1,-1)[slot])))
        with patch.object(old,'ROLES',ROLES):
            groups.append(old.summary(rows))
        ns.extend(r['ns'][ROLES.index('carry')] for r in rows)
        branches += sum(r['branches'] for r in rows)
    gains = [g['carry']['legal']-z['carry']['legal'] for g,z in zip(groups,_read(reference)['groups'],strict=True)]
    checks = old.assess(groups)
    checks['advance'] = checks['carry'] and sum(gains[1:])>0 and min(gains[1:])>=0
    return dict(groups=groups,errors=errors,latency=old.timing.latency(ns),cpu=cpu,branches=branches,
             passed=checks,gains=gains,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json.gz',d)
    for k in ROLES:
        print(k,[(g[k]['legal'],g[k]['stable'],len(g[k]['zero']['lost']),g[k]['curve']) for g in d['groups']])
    print(d['passed'],d['latency'],d['gains'],d['cpu'],d['branches'])
