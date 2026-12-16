"""Reconstruct every rate from permitted observations and measure held reaches."""
from pathlib import Path
import numpy as np
from . import shared_reach as skill
from .shared_reach_trials import ROOT
from . import drive_observer_score as obs

SCENES = ('table','weak','wrist')
CONTROLS = ('cold','shuffled','paced','immediate')


def compare(errors):
    a = errors['online']
    out = {}
    for role,b in errors.items():
        margins = b-a
        out[role] = dict(mean=float(np.mean(b)),gain=int(np.sum(margins>1e-8)),
                         loss=int(np.sum(margins< -1e-8)),
                         leave_best=float((margins.sum()-margins.max())/(len(a)-1)))
    return out


def gates(stats):
    practice = all(stats[s]['online']['mean']<=.90*stats[s][k]['mean'] and stats[s][k]['leave_best']>0
                   for s in ('table','wrist') for k in CONTROLS)
    updating = all(stats[s]['online']['mean']<=(.9 if s=='weak' else 1.05)*stats[s]['frozen']['mean']
                   for s in SCENES)
    return dict(practice=practice,updating=updating)


def report():
    path = ROOT/'trials.json.gz'
    d = obs._read(path)
    assert all(obs.digest(p)==v for p,v in d['pins'].items())
    data,_ = obs.load(set())
    priors = [skill.fit(data['q'][:,0],data['ref'],k) for k in (False,True)]
    stats,summary = {},[]
    for scene,n in zip(SCENES,(12,12,8),strict=True):
        rows = [r for r in d['rows'] if r['scene']==scene]
        assert len({r['index'] for r in rows})==len(rows)==n
        if scene=='table':
            assert not set(data['launch'])&{r['index'] for r in rows}
        for r in rows:
            errors = {}
            for k in skill.ROLES:
                t = r['trials'][k]
                m = skill.Motor(k,priors[k=='shuffled'],r['stride'])
                q,ref = map(np.array,(t['q'],t['ref']))
                assert q.shape==ref.shape==(7,5)
                for i in range(6):
                    cmd = m.step(q[i],ref[i],np.array(r['goal']),6-i)
                    np.testing.assert_array_equal(cmd,t['u'][i])
                assert t['labels']==m.labels==(15 if k in ('online','shuffled','cold') else 0)
                errors[k] = ((q[-1]-r['goal'])*1000).tolist()
            summary.append(dict(index=r['index'],scene=scene,errors=errors))
        stats[scene] = compare({k:np.mean(np.abs([r['errors'][k] for r in summary if r['scene']==scene]),axis=1)
                               for k in skill.ROLES})
    timing = {}
    for k in skill.ROLES:
        ns = np.array([r['trials'][k]['ns'] for r in d['rows']])
        timing[k] = dict(first_us=float(np.mean(ns[:,0])/1000),rest_us=float(np.mean(ns[:,1:])/1000),
                         p99_us=float(np.percentile(ns,99)/1000),max_us=float(np.max(ns)/1000),
                         late=int(np.sum(ns>1e9/60)))
    return dict(cpu=d['cpu'],timing=timing,stats=stats,passed=gates(stats),rows=summary,
                pins={str(f.resolve().relative_to(Path.cwd())):obs.digest(f) for f in (path,Path(__file__))})


if __name__=='__main__':
    r = report()
    obs._write(ROOT/'results.json',r)
    print(r['cpu'],r['passed'],r['timing']['online'])
    for s,g in r['stats'].items():
        for k,x in g.items():
            print(s,k,round(x['mean'],2),x['gain'],x['loss'],round(x['leave_best'],2))
