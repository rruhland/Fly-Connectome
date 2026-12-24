"""CL970. Estimate camera offset from the last drop and current stationary image."""
import json
from pathlib import Path
from statistics import median,mean
import sys
from time import process_time
from unittest.mock import patch

from . import fresh_grips as panel, throw_probe as throw
from .fresh_grips import job,trial,arc,sim,policy,target,PRIOR,offers

ROOT = Path('artifacts/cl970_relative_grip')
ROLES = ('broad','once','raw','recent')


class Offset:
    def __init__(self,role):
        self.role = role
        self.biases = []
        self.last = None

    def read(self,image):
        if self.role=='recent' or not self.biases or image is None:
            return self.last
        return image+mean(self.biases)

    def update(self,image,origin,lesson):
        v = lesson['original' if self.role=='raw' else 'adjusted']
        if v is None or (self.role=='once' and self.biases):
            return
        self.last = v-sum(origin)
        if image is not None and self.role!='recent':
            self.biases.append(self.last-image)


def view(key,angle,level):
    values = arc.study.learned_ready.empty_view(key,angle,level)
    return median(values) if values else None


def path(g):
    return ROOT/f'part-{g}.json.gz'


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    cutoff = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    slope = json.loads(PRIOR.read_text())['slope']
    memory = {k:Offset(k) for k in ROLES}
    prior = sim.play.read(panel.ROOT/f'part-{g}.json.gz')
    rows = []
    with (job.room.view(g),job.pair.host.delivery(cutoff),patch.object(job,'STATE',trial.prior.STATE),
          job.run.study.control.ceiling.original(job.SCRIPT) as engine):
        for key,level,angle,j in offers(g):
            image = view(key,angle,level)
            cache = {target(r['estimate']):(r,'968/'+r['role']) for r in prior if r['seed']==key['seed']}
            with job.run.exposure_cache.shared():
                for k,m in memory.items():
                    estimate = m.read(image)
                    tag = target(estimate)
                    if tag not in cache:
                        controller = policy(engine,g)
                        with job.pair.stream(controller) as act:
                            args = (key,level,angle,j,k,estimate)
                            cache[tag] = job.run.base.issue(args,controller,act,model,59 if level is None else 239),k
                    r,source = cache[tag]
                    lesson = throw.learn(r['detections'],slope)
                    m.update(image,r['prefix']['origin'],lesson)
                    rows.append(dict(r,role=k,estimate=estimate,source=source,lesson=lesson,
                                     image=image,drift=lesson['drift'],after=m.last,offsets=m.biases.copy()))
                    print(g,key['seed'],k,source,tag,image,estimate,len(r['contacts']),flush=True)
    sim.play.save(path(g),rows)
    print('CPU',process_time()-start)


if __name__=='__main__':
    generate(int(sys.argv[1]))
