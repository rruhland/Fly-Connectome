"""CL988. Outcome-restricted learners with the same two optical channels."""
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import cross_view as play
from .cross_view import motor,sim,trial,throw,target,PRIOR,job

ROOT = Path('artifacts/cl988_one_lesson')
ROLES = ('once','relay','replace')


class Memory(play.Memory):
    def __init__(self,mode):
        super().__init__('chain')
        self.mode = mode
        self.count = 0

    def update(self,cue,lesson,origin):
        if lesson['adjusted'] is not None and (self.count==0 or self.mode=='replace'):
            if self.mode=='replace':
                self.entries = [(None,None)]*len(self.entries)
            self.count += 1
            super().update(cue,lesson,origin)
        elif self.mode=='relay' and cue['method']!='fixed':
            self.entries.append((cue['estimate'],None))
        else:
            super().update(cue,dict(adjusted=None),origin)


def path(g):
    return ROOT/f'part-{g}.json.gz'


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    body = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    cutoff = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    slope = json.loads(PRIOR.read_text())['slope']
    old = iter(sim.play.read(play.path(g)))
    memory = {k:Memory(k) for k in ROLES}
    rows = []
    with (job.pair.host.delivery(cutoff),patch.object(job,'STATE',trial.prior.STATE),
          job.run.study.control.ceiling.original(motor.SCRIPT) as engine):
        for (key,level,angle,j),place,wrist,offset in play.offers(g):
            refs = {k:next(old) for k in play.ROLES}
            state = refs['fixed']
            assert state['role']=='fixed' and state['seed']==key['seed']
            cache = {}
            for k,r in refs.items():
                cache.setdefault(target(r['estimate']),(k,r))
            with play.view(g,key,place,wrist,offset),job.run.exposure_cache.shared():
                for k,m in memory.items():
                    cue = m.read(state['edges'],state['estimate'])
                    tag = target(cue['estimate'])
                    if tag not in cache:
                        controller = motor.policy(engine,g,'retain')
                        with job.pair.stream(controller) as act:
                            args = key,level,angle,j,k,cue['estimate']
                            cache[tag] = (k,job.run.base.issue(args,controller,act,body,59))
                    label,r = cache[tag]
                    lesson = throw.learn(r['detections'],slope)
                    # The parent archive already contains the trace on a cache hit.
                    rows.append(dict(seed=key['seed'],role=k,cue=cue,source=label,lesson=lesson,
                                     new=r if label==k else None))
                    m.update(cue,lesson,r['prefix']['origin'])
                    print(g,key['seed'],k,cue['method'],tag,label,flush=True)
    assert next(old,None) is None
    sim.play.save(path(g),rows)
    print('CPU',process_time()-start)


if __name__=='__main__':
    generate(int(sys.argv[1]))
