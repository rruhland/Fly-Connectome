"""CL904. New temporal comparisons using the unmodified CL902 calibration."""
from contextlib import contextmanager
import os
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
from . import ready_response as run, ready_response_score as score, motion_prior
from .ready_response import sim, job, study, verify, prior, audit

ROOT=Path('artifacts/cl904_table_rhythm')
ROLES=('table','short')
SCRIPT=Path(__file__).with_suffix('.cjs')


@contextmanager
def player(g,role):
    with patch.dict(os.environ, CL904_PRIOR=role, NODE_OPTIONS=f'--require={SCRIPT.resolve()}'), \
            run.player(g,'cold') as engine:
        yield engine


def path(g):
    return ROOT/f'games-{g}.json.gz'


def trial(g):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    files={Path(__file__),SCRIPT,ROOT/'PROTOCOL.md',motion_prior.PRIOR,
           SCRIPT.with_name('motion_prior.cjs'),SCRIPT.with_name('rebound_power.cjs'),
           Path(run.__file__),Path(score.__file__),run.SCRIPT,run.job.SCRIPT}
    old=audit.load(run.path(g), files)
    rows=[]
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    with run.setup(g):
        for role in ROLES:
            with player(g,role) as engine:
                for b,(key,level,angle,j) in zip([r for r in old['rows'] if r['role']=='cold'],run.offers(g),strict=True):
                    estimate=b['estimate']
                    prefix=study.start(engine,key,estimate)
                    assert prefix==b['prefix']
                    with job.prepared(angle,level,prefix,key['sign']):
                        r=sim.motor.offer(key,role,model,lambda header,obs:engine(None,obs))
                    r.update(level=level,angle=angle,offer=j,prefix=prefix,estimate=estimate)
                    assert all('initial' in t['readout'] for t in r['trace'] if t.get('readout'))
                    with patch.object(study.ready,'prepared',lambda *args:job.prepared(*args,key['sign'])):
                        v,info=prior.verify(r,key,level,angle,j,role,estimate,engine)
                    score.check_response(run.move(g%2,key['sign']),v,'cold')
                    if level is None:
                        m=dict(seed=v['seed'],allowed=any(t['started'] for t in v['trace']),
                               wrote=any(any(t['issued']) for t in v['trace']))
                    else:
                        m=verify.panel_score.metrics(v)
                        m['motion']=prior.measured_motion(v)
                    r['metrics']=dict(m,group=g,offer=j,**info)
                    rows.append(json.loads(json.dumps(r,default=lambda x:x.item(),allow_nan=False)))
                    print(g,role,j,len(r['contacts']),flush=True)
    sim.play.save(path(g),dict(rows=rows,cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):audit.digest(p) for p in files}))


if __name__=='__main__':
    trial(int(sys.argv[1]))
