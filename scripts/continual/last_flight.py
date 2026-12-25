"""CL994. Delete just one observation while preserving the complete prefix."""
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import slip_history as source
from .slip_history import base
from .cross_view import job,sim,trial,motor

ROOT = Path('artifacts/cl994_last_flight')
INDICES = (7,8,9,11,12,13)


def path(g):
    return ROOT/f'part-{g}.json.gz'


def offers(g):
    rows = iter(sim.play.read(source.path(g)))
    fallback = json.loads(base.learn.MODEL.read_text())['fallback']
    model = json.loads(base.pivot.SOURCE.read_text())['model']
    past = []
    frames = []
    for case,place,wrist,offset in source.offers(g):
        key,level,angle,j = case
        batch = {k:next(rows) for k in source.ROLES}
        ref = batch['filter']
        assert ref['seed']==key['seed']
        if j in INDICES:
            with base.view(g,key,place,wrist,offset):
                current = base.observe(key,level,angle)
                assert base.links(current,frames,model)==ref['edges']
                x = current['x']
                default = fallback[0]+fallback[1]*x[0]+fallback[2]*x[1] if x else 0.
            yield case,place,wrist,offset,batch,past,default
        elif j<max(INDICES):
            with base.view(g,key,place,wrist,offset):
                current = base.observe(key,level,angle)
        if j<=max(INDICES):
            frames.append(current)
        past.append(ref)


def read(past,ref,default):
    learner = source.memory('filter')
    for i,r in enumerate(past):
        lesson = r['lesson'] if i<len(past)-1 else dict(adjusted=None)
        learner.update(r['cue'],lesson,r['prefix']['origin'])
    return learner.read(ref['edges'],default)


def match(batch,estimate):
    return next((k for k,r in batch.items() if base.target(r['estimate'])==base.target(estimate)),None)


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    body = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    rows = []
    with (source.guard(),job.pair.host.delivery(cost),patch.object(job,'STATE',trial.prior.STATE),
          job.run.study.control.ceiling.original(motor.SCRIPT) as engine):
        for case,place,wrist,offset,batch,past,default in offers(g):
            key,level,angle,j = case
            cue = read(past,batch['filter'],default)
            label = match(batch,cue['estimate'])
            r = None
            if label is None:
                with base.view(g,key,place,wrist,offset):
                    controller = motor.policy(engine,g,'retain')
                    with job.pair.stream(controller) as act:
                        r = job.run.base.issue((*case,'omit',cue['estimate']),controller,act,body,59)
            rows.append(dict(seed=key['seed'],cue=cue,source=label,new=r))
            print(g,key['seed'],label,flush=True)
    sim.play.save(path(g),rows)
    print('CPU',process_time()-start)


if __name__=='__main__':
    generate(int(sys.argv[1]))
