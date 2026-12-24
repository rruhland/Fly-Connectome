"""CL985. Compare two responses to gaps in wrist tracking after the same lesson."""
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import failure_transfer as source
from .failure_transfer import job,sim,trial,learn

ROOT = Path('artifacts/cl985_roll_gap')
ROLES = ('retain','online')
SCRIPT = 'roll_gap'


def policy(engine,g,k):
    def start(header,sample):
        return engine(dict(header,method=k) if header is not None else None,sample)
    return source.policy(start,g)


def offers(g):
    for case,place,wrist in source.offers(g):
        if case[1] is None or case[3]%2:
            yield case,place,wrist


def path(g):
    return ROOT/f'part-{g}.json.gz'


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    body = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    refs = {r['seed']:r for r in sim.play.read(source.path(g)) if r['role']=='recall'}
    rows = []
    with (job.pair.host.delivery(cost),patch.object(job,'STATE',trial.prior.STATE),
          job.run.study.control.ceiling.original(SCRIPT) as engine):
        for (key,level,angle,j),place,wrist in offers(g):
            ref = refs[key['seed']]
            with learn.view(g,key,place,wrist),job.run.exposure_cache.shared():
                for k in ROLES:
                    controller = policy(engine,g,k)
                    with job.pair.stream(controller) as act:
                        args = key,level,angle,j,k,ref['estimate']
                        r = job.run.base.issue(args,controller,act,body,59)
                    assert r['prefix']==ref['prefix']
                    rows.append(r)
                    print(g,key['seed'],k,len(r['contacts']),r['end'],flush=True)
    sim.play.save(path(g),rows)
    print('CPU',process_time()-start)


if __name__=='__main__':
    generate(int(sys.argv[1]))
