"""CL833. Paired estimates with equal response orientation and preparation time."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import body_level_score as prior

study=prior.study
ROOT=Path('artifacts/cl833_fixed_direction')
SCRIPT='fixed_direction'
ROLES=('learn','body','exact')
SOURCE=study.ROOT/'observations.json'


def cases(g):
    for record in study_cases(g):
        if record[4]=='body':
            yield (*record[:4],'learn',0.)
        yield record


study_cases=study.cases


def path(g):
    return ROOT/f'part-{g}.json.gz'


@contextmanager
def engine_config():
    # Read the unchanged CL830 calibration captures for every role.
    with patch.multiple(study,SCRIPT=SCRIPT,cases=cases,path=path):
        yield


def generate(g):
    with engine_config():
        return study.generate(g)


def load():
    sim=study.sim
    assert json.loads(SOURCE.read_text())==json.loads(json.dumps(study.collect()))
    groups={k:[] for k in ROLES}
    waits={k:[] for k in ROLES}
    hashes={str(SOURCE):sha256(SOURCE.read_bytes()).hexdigest()}
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(SCRIPT) as engine:
        for g in range(4):
            p=path(g)
            hashes[str(p)]=sha256(p.read_bytes()).hexdigest()
            with study.baseline.scene.view(g,20+g):
                for r,args in zip(sim.play.read(p),cases(g),strict=True):
                    v,info=prior.verify(r,*args,engine)
                    k=r['role']
                    if r['level'] is None:
                        waits[k].append(dict(seed=v['seed'],allowed=any(t['started'] for t in v['trace']),
                                             wrote=any(any(t['issued']) for t in v['trace']),**info))
                    else:
                        m=prior.audit.panel_score.metrics(v)
                        m['threshold_from_target']=m['motion']
                        m['motion']=prior.measured_motion(v)
                        groups[k].append(dict(m,group=g,offer=r['offer'],**info))
    return dict(prior.grade(groups,waits),groups=groups,waits=waits,hashes=hashes)


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['generate']:
        with ProcessPoolExecutor(4) as pool:
            print('CPU',sum(pool.map(generate,range(4))))
    elif sys.argv[1:]==['verify']:
        start=process_time()
        d=load()
        (ROOT/'results.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
        print(d['tests'],'CPU',process_time()-start)
    else:
        raise SystemExit('Use generate or verify')
