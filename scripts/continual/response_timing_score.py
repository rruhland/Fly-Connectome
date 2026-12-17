"""CL408. Compare effects under the same initial motor and camera evidence."""
from pathlib import Path
import numpy as np
from . import response_timing_trials as trial
from .response_timing_trials import ROOT,agent,CUT,ROLES,job,digest,_read,_write


def stats(rows):
    def describe(k):
        idx = ROLES.index(k)
        def compare(name):
            i = ROLES.index(name)
            delta = [int(r['y'][idx][0])-int(r['y'][i][0]) for r in rows]
            def ids(value):
                return [[r['id'],r['leg']] for r,x in zip(rows,delta,strict=True) if x==value]
            return dict(saved=ids(1),lost=ids(-1))
        return dict(n=len(rows),legal=sum(r['y'][idx][0] for r in rows),stable=sum(all(r['y'][idx]) for r in rows),
          hit=sum(r['tick'][idx]>0 for r in rows),median=float(np.median([r['lead'][idx] for r in rows])),
          visual=compare('visual'),current=compare('current'))
    return {k:describe(k) for k in ROLES}


def groups(rows):
    def select(blocks):
        return stats([r for r in rows if r['i']//4 in blocks])
    return dict(all=stats(rows),changed=select([1,2,4,5]),ordinary=select([0,3]),normal=select([0]),
         sensor=select([3]),body=select([1,4]),joint=select([2,5]),
         early=stats([r for r in rows if not r['leg'] and r['i']%4==0]),
         delayed=stats([r for r in rows if r['setting'][:2]==[1.,2]]),
         weak=stats([r for r in rows if r['setting'][:2]==[.8,0]]))


def assess(data):
    def pool(k,group='changed',what='legal'):
        return sum(g[group][k][what] for g in data)
    def primary(k):
        return (all(g['changed'][k]['legal']>g['changed']['visual']['legal'] and
                    g['ordinary'][k]['legal']>=g['ordinary']['visual']['legal']-2 for g in data)
            and pool(k,what='stable')>pool('visual',what='stable')
            and pool(k)>max(pool('constant'),pool('simple')))
    carry = (all(g['changed']['carry']['legal']>=g['changed']['current']['legal'] for g in data)
         and pool('carry')>=pool('current')+3 and pool('carry',what='stable')>=pool('current',what='stable'))
    return dict(advance=[k for k in ('current','carry') if primary(k)],memory=carry,
        integrated=pool('current','joint')>=3+max(pool('visual','joint'),pool('body','joint')))


def report():
    files = {Path(__file__)}
    metas,panels = [],[]
    m = job.motor.Motor(False)
    coef,train = trial.training(files)
    for panel in (0,1):
        path = ROOT/f'case-{panel}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        np.testing.assert_array_equal(d['coef'],coef)
        history = None
        for r,(i,j,uid,s,sign,x) in zip(d['rows'],trial.cases(panel,files),strict=True):
            assert (i,j,uid)==(r['i'],r['leg'],r['id'])
            assert list(trial.setting(panel,i))==r['setting']
            predictions = [agent.read(m.observer,train,x,sign,mode)[0] for mode in (False,True)]
            raw = np.stack([agent.issue(p,0.) for p in predictions])
            q = np.array(r['enc'])
            np.testing.assert_array_equal(q[0,0],agent.sensor.encoder(s['q'][:5]))
            np.testing.assert_array_equal(q[1,0],q[0,0])
            u,leads = agent.choices(coef,m.limits,predictions,raw,q,history)
            np.testing.assert_array_equal(u,r['commands'])
            np.testing.assert_array_equal(leads,r['lead'])
            history = leads[2]
            assert min([t for t in r['tick'] if t>0]+[100])>10.
            if r['setting'][2]==1.:
                np.testing.assert_allclose(u[0,:1],u[7,:1],atol=1.e-12,rtol=0.)
        panels.append(groups(d['rows']))
        metas.append(dict(branches=sum(v['branches'] for v in d['rows']),cpu=d['cpu']))
    return dict(panels=panels,decision=assess(panels),meta=metas,
       pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(ROLES)
    for g in d['panels']:
        for k,v in g.items():
            print(k,v['visual']['n'],[(r['legal'],r['stable']) for r in v.values()],
                  [round(v[z]['median'],2) for z in ('current','carry','simple')])
    print(d['decision'],d['meta'])
