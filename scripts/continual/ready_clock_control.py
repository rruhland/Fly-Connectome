"""CL844. Intervene only with the estimate available after empty preparation."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
from time import process_time
from unittest.mock import patch
import numpy as np
from . import ready_clock as clock, clock_ceiling as ceiling
desk,sim=ceiling.desk,ceiling.sim
ROOT=clock.ROOT
SCRIPT='ready_clock_control'
ROLES=('local','carry')
CALIBRATION=ROOT/'calibration.json'
COMPARISON=ceiling.ROOT/'results.json'


@contextmanager
def calibrated_engine(script,assignments):
    with ceiling.original(script) as base:
        upcoming=None
        def send(header,sample):
            nonlocal upcoming
            if header is not None:
                assert upcoming is None
                prefix=base(header,sample)
                original,upcoming=next(assignments)
                assert prefix['origin']==original['origin']
                readings=np.array([v['measured'][1:4] for v in prefix['prep']])
                np.testing.assert_array_equal(clock.optics.study.motion.native.logs.counts(readings),original['q'])
                return prefix
            if upcoming is not None:
                sample=dict(sample,delay=upcoming*.001)
                upcoming=None
            return base(None,sample)
        yield send
        assert next(assignments,None) is None and upcoming is None


def bind(groups,role):
    data=json.loads(CALIBRATION.read_text())
    assert data['passed'][role]
    obs=sim.play.read(clock.SOURCE)['rows']
    def packets():
        for g in groups:
            for j,(key,*_) in enumerate(desk.cases(g,role)):
                i=4*g+j
                assert obs[i]['seed']==data['rows'][i]['seed']==key['seed']
                yield obs[i],data['rows'][i][role]
    return patch.object(sim.play,'engine',lambda script:calibrated_engine(script,packets()))


def run(job):
    k,g=job
    with bind([g],k):
        return desk.generate((ROOT,SCRIPT,k,g))


def grade(groups,waits,errors):
    scores={k:desk.prior.audit.panel_score.summary(v) for k,v in groups.items()}
    effects={}
    tests={}
    for role in ROLES:
        effects[role]={}
        for k in ('constant','body','exact','local'):
            if k==role:
                continue
            v=desk.prior.audit.comparison(groups[role],groups[k])
            for field in ('pair','triple'):
                v[field+'_group']=[sum(t[field] for t,r in zip(v['records'],groups[role],strict=True)
                                       if r['group']==g) for g in range(6)]
            effects[role][k]=v
        b,c=effects[role]['body'],effects[role]['constant']
        s,base=scores[role],scores['body']
        tests[role]=dict(hits=min(b['net'],b['triple'])>=2 and min(b['pair_trim'],b['triple_trim'])>0,
                         losses=max(b['pair_losses'],b['triple_losses'])<=1,
                         specific=min(c['net'],c['triple'])>=0 and max(c['net'],c['triple'])>0,
                         height=s['target_hits']>=base['target_hits'],motion=desk.prior.audit.audit.movement(s,base),
                         permission=not b['new_misses'] and not s['early'] and not any(
                             r['allowed'] or r['wrote'] for r in waits[role]))
    e=effects['carry']['local']
    learned=(errors['carry']<errors['local'] and min(e['net'],e['triple'])>0 and
             max(e['pair_losses'],e['triple_losses'])==0)
    return dict(scores=scores,effects=effects,tests=tests,passed={k:all(v.values()) for k,v in tests.items()},
                memory=learned)


def audit():
    cal=json.loads(CALIBRATION.read_text())
    assert cal['rows']==clock.calibrate()
    ref=json.loads(COMPARISON.read_text())
    groups,waits=ref['groups'],ref['waits']
    hashes={str(p):sha256(p.read_bytes()).hexdigest() for p in (COMPARISON,CALIBRATION)}
    for role in ROLES:
        with bind(range(6),role):
            d=desk.audit(ROOT,SCRIPT,role)
        groups.update(d['groups'])
        waits.update(d['waits'])
        hashes.update(d['hashes'])
        assert all(a['gate']==b['gate'] for a,b in zip(groups[role],groups['body'],strict=True))
    return dict(grade(groups,waits,cal['scores']['release']),groups=groups,waits=waits,hashes=hashes)


if __name__=='__main__':
    start=process_time()
    with ProcessPoolExecutor(3) as pool:
        cpu=sum(pool.map(run,[(k,g) for g in range(6) for k in ROLES]))
    d=audit()
    (ROOT/'results.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    print(d['tests'],d['memory'],'CPU',cpu+process_time()-start)
