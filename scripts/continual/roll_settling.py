"""CL993. Matched wrist adaptation on two simulated roll actuators."""
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import slip_history as source
from .cross_view import job,trial,sim,view,motor

ROOT = Path('artifacts/cl993_roll_settling')
ROLES = ('online','fixed')
LAWS = ('original','ringing')
SCRIPT = 'roll_settling'


def policy(engine,g,role,law):
    def start(header,sample):
        return engine(dict(header,ringing=law=='ringing') if header is not None else None,sample)
    return motor.policy(start,g,role)


def path(g):
    return ROOT/f'part-{g}.json.gz'


def offers(g):
    refs = {r['offer']:r for r in sim.play.read(source.path(g)) if r['role']=='filter'}
    for case,place,wrist,offset in source.offers(g):
        if case[3] in (7,8,11,12,20,21):
            yield case,place,wrist,offset,refs[case[3]]


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    body = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    rows = []
    with (source.guard(),job.pair.host.delivery(cost),patch.object(job,'STATE',trial.prior.STATE),
          job.run.study.control.ceiling.original(SCRIPT) as engine):
        for (key,level,angle,j),place,wrist,offset,ref in offers(g):
            with view(g,key,place,wrist,offset),job.run.exposure_cache.shared():
                for law in LAWS:
                    for k in ROLES:
                        controller = policy(engine,g,k,law)
                        with job.pair.stream(controller) as act:
                            args = key,level,angle,j,k,ref['estimate']
                            r = job.run.base.issue(args,controller,act,body,179 if level else 59)
                        assert r['prefix']==ref['prefix']
                        rows.append(dict(r,law=law))
                        print(g,key['seed'],law,k,len(r['contacts']),r['end'],flush=True)
    sim.play.save(path(g),rows)
    print('CPU',process_time()-start)


if __name__=='__main__':
    generate(int(sys.argv[1]))
