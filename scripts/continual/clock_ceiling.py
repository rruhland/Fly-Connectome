"""CL843. Diagnostic with known exposure age compared to an unknown constant."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import desk_intervention as desk

ROOT=Path('artifacts/cl843_clock_ceiling')
SCRIPT='clock_ceiling'
ROLES=('exact','constant')
sim=desk.sim
original=sim.play.engine


def ages(groups):
    for g in groups:
        with desk.panel.view(g):
            for key,level,angle,j in desk.panel.offers(g):
                yield sim.motor.prior.rig_for(key['mode'],key['flex'])[1].age


def bind(groups,role):
    # Resolve the scheduled sensor in the evaluator before patching the
    # current view. The assisted controller sees only the age in seconds.
    values=iter(list(ages(groups)))
    @contextmanager
    def engine(script):
        with original(script) as base:
            def step(header,sample):
                if header is not None:
                    assert header['variant']==role
                    age=next(values)
                    header=dict(header,variant=age if role=='exact' else .05)
                return base(header,sample)
            yield step
            assert next(values,None) is None
    return patch.object(sim.play,'engine',engine)


def run(job):
    k,g=job
    with bind([g],k):
        return desk.generate((ROOT,SCRIPT,k,g))


def grade(groups,waits):
    scores={k:desk.prior.audit.panel_score.summary(v) for k,v in groups.items()}
    effects={k:desk.prior.audit.comparison(groups['exact'],groups[k]) for k in ('body','constant')}
    for v in effects.values():
        for field in ('pair','triple'):
            v[field+'_group']=[sum(t[field] for t,r in zip(v['records'],groups['exact'],strict=True)
                                  if r['group']==g) for g in range(6)]
    e,c=effects['body'],effects['constant']
    s,b=scores['exact'],scores['body']
    tests=dict(hits=min(e['net'],e['triple'])>=2,losses=max(e['pair_losses'],e['triple_losses'])<=1,
               specificity=min(c['net'],c['triple'])>=0 and max(c['net'],c['triple'])>0,
               band=s['target_hits']>=b['target_hits'],permission=not e['new_misses'] and not s['early'] and
               not any(r['allowed'] or r['wrote'] for r in waits['exact']),motion=desk.prior.audit.audit.movement(s,b))
    return dict(scores=scores,effects=effects,tests=tests,passed=all(tests.values()))


def audit():
    groups,waits,hashes={},{},{}
    for k in ROLES:
        with bind(range(6),k):
            d=desk.audit(ROOT,SCRIPT,k)
        groups.update(d['groups'])
        waits.update(d['waits'])
        hashes.update(d['hashes'])
    for k in ROLES:
        for a,b in zip(groups[k],groups['body'],strict=True):
            assert a['gate']==b['gate'] and a['seed']==b['seed']
    return dict(grade(groups,waits),groups=groups,waits=waits,hashes=hashes,ages=list(ages(range(6))))


if __name__=='__main__':
    start=process_time()
    with ProcessPoolExecutor(3) as pool:
        cpu=sum(pool.map(run,[(r,g) for g in range(6) for r in ROLES]))
    d=audit()
    (ROOT/'results.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    print(d['tests'],'CPU',cpu+process_time()-start)
