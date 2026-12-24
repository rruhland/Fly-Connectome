"""CL842. Test the original camera pair after observing the pre-drop adjustment."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import wrist_rebound_score as optics, desk_intervention as desk

ROOT=Path('artifacts/cl842_preparation_memory')
SCRIPT='preparation_memory'
ROLES=('observed','strong')
SOURCE=optics.study.ROOT/'frames.json.gz'
panel,sim=desk.panel,desk.sim
underlying=sim.play.engine


def select(wrist,side,encoders,lever,bank):
    w=optics.wrist(wrist)
    s=optics.side(side,encoders,lever,bank)
    if not optics.decide(w,s)['joint']:
        return []
    return sorted(np.argsort([v['error'] for v in s['filters']])[:2].tolist())


def records(groups):
    data=sim.play.read(SOURCE)
    bank=json.loads(optics.study.BANK.read_text())
    strong=sorted(np.argsort(-np.linalg.norm(bank,axis=1))[:2].tolist())
    for g in groups:
        for r,b in zip(data['rows'][4*g:4*g+4],desk.cases(g,'observed'),strict=True):
            key=b[0]
            assert key['seed']==r['seed'] and key['flex']==r['initial_flex']
            # The renderer stores four counterfactual sensor pairs. Recover
            # only the original stream, with both moving parts if present.
            i=int(r['initial_flex'])
            obs=r['obs']
            yield dict(seed=r['seed'],q=r['q'],origin=r['origin'],strong=strong,
                       observed=select(obs[f'wrist{i}{i}'],obs[f'side{i}'],r['q'],data['lever'],bank))


def bind(groups,role):
    @contextmanager
    def engine(script):
        source=iter(records(groups))
        with underlying(script) as base:
            calibration=None
            def step(header,sample):
                nonlocal calibration
                if header is not None:
                    assert header['variant']==role
                    prefix=base(header,sample)
                    data=next(source)
                    assert prefix['origin']==data['origin']
                    q=[t['measured'][1:4] for t in prefix['prep']]
                    np.testing.assert_array_equal(optics.study.motion.native.logs.counts(np.array(q)),data['q'])
                    calibration=data[role]
                    return prefix
                if calibration is not None:
                    sample=dict(sample,calibration=calibration)
                    calibration=None
                return base(None,sample)
            yield step
            assert next(source,None) is None and calibration is None
    return patch.object(sim.play,'engine',engine)


def run(job):
    role,g=job
    with bind([g],role):
        return desk.generate((ROOT,SCRIPT,role,g))


def grade(groups,waits):
    scores={k:desk.prior.audit.panel_score.summary(v) for k,v in groups.items()}
    effects={k:desk.prior.audit.comparison(groups['observed'],groups[k]) for k in ('body','strong')}
    for v in effects.values():
        for key in ('pair','triple'):
            v[key+'_group']=[sum(t[key] for t,r in zip(v['records'],groups['observed'],strict=True)
                                 if r['group']==g) for g in range(6)]
    e,a=effects['body'],effects['strong']
    s,b=scores['observed'],scores['body']
    tests=dict(hits=e['net']>=2 and e['triple']>=1 and e['pair_trim']>0 and e['triple_trim']>=0,
               losses=e['pair_losses']==e['triple_losses']==0,
               specificity=min(a['net'],a['triple'])>=0 and max(a['net'],a['triple'])>0,
               height=s['target_hits']>=b['target_hits'],permission=not e['new_misses'] and not s['early']
               and not any(v['allowed'] or v['wrote'] for v in waits['observed']),
               motion=desk.prior.audit.audit.movement(s,b) and s['median_post_stop_deg']<=b['median_post_stop_deg']*1.1)
    return dict(scores=scores,effects=effects,tests=tests,passed=all(tests.values()))


def audit():
    assignments=list(records(range(6)))
    groups,waits,hashes={},{},{str(SOURCE):sha256(SOURCE.read_bytes()).hexdigest()}
    for role in ROLES:
        with bind(range(6),role):
            d=desk.audit(ROOT,SCRIPT,role)
        groups.update(d['groups'])
        waits.update(d['waits'])
        hashes.update(d['hashes'])
    for g in range(6):
        control=[r for r in sim.play.read(panel.path(g)) if r['role']=='body']
        files=[sim.play.read(ROOT/f'{role}-{g}.json.gz') for role in ROLES]
        for j,(b,x,y) in enumerate(zip(control,*files,strict=True)):
            a=assignments[4*g+j]
            assert b['seed']==x['seed']==y['seed']==a['seed']
            for row in (x,y):
                for t,u in zip(b['trace'],row['trace'],strict=True):
                    assert t['started']==u['started']
                    if t['started']:
                        break
                    assert t==u
            if not a['observed']:
                assert x['trace']==b['trace']
            if a['observed']==a['strong']:
                assert x['trace']==y['trace']
    return dict(grade(groups,waits),assignments=assignments,hashes=hashes,groups=groups,waits=waits)


if __name__=='__main__':
    start=process_time()
    with ProcessPoolExecutor(3) as pool:
        cpu=sum(pool.map(run,[(r,g) for g in range(6) for r in ROLES]))
    d=audit()
    (ROOT/'results.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    print(d['tests'],'CPU',cpu+process_time()-start)
