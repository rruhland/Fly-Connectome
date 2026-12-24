"""CL968. Independent histories with a restored grip and changing ball response."""
from contextlib import contextmanager
import json
import math
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import arc_drift as arc
from .drift_ready import sim, job, trial, policy, PRIOR

ROOT = Path('artifacts/cl968_fresh_grips')
ROLES = ('broad','complete','direction','reset')


def offers(g):
    a,b = ((1.25,-2.25),(2.25,-1.25))[g//2]
    for j in range(7):
        i = j-int(j>=3)
        key = dict(seed=96801+7*g+j,sign=(1,-1,0)[(2*g+j)%3],flex=bool((i+g+1)%2),
                   mode='slow' if g%2==0 else 'roll',swap=False)
        level = None if j==2 else (.74,.83)[(i+i//2+g//2)%2]
        angle = (b if j in (3,4) else a)*(-1)**g
        yield key,level,angle,j


class Calibration(arc.study.Memory):
    def update(self,origin,v):
        if v is not None and self.role=='direction':
            self.estimate = (math.copysign(1.75,v) if v else 0.)-sum(origin)
            return self.estimate
        return super().update(origin,v)


def target(estimate):
    step = 360/4096
    return min(11,max(-11,math.floor(-(estimate or 0)/(3*step)+.5)))


@contextmanager
def experiment():
    with patch.multiple(arc.study,ROOT=ROOT,offers=offers,ROLES=ROLES):
        yield


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    cutoff = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    memory = {k:Calibration(k,json.loads(PRIOR.read_text())['slope']) for k in ROLES}
    rows = []
    with (experiment(),job.room.view(g),job.pair.host.delivery(cutoff),patch.object(job,'STATE',trial.prior.STATE),
          job.run.study.control.ceiling.original(job.SCRIPT) as engine):
        for key,level,angle,j in offers(g):
            cache = {}
            with job.run.exposure_cache.shared():
                for k,m in memory.items():
                    origin = target(m.estimate)
                    if origin not in cache:
                        controller = policy(engine,g)
                        with job.pair.stream(controller) as act:
                            args = (key,level,angle,j,k,m.estimate)
                            cache[origin] = job.run.base.issue(args,controller,act,model,59 if level is None else 239)
                    r = cache[origin]
                    assert r['prefix']['origin'][1:4]==[origin*360/4096]*3
                    v = (arc.original if k=='complete' else arc.speed)(r)
                    rows.append(dict(r,role=k,estimate=m.estimate,source=r['role'],drift=v,
                                     after=m.update(r['prefix']['origin'],v)))
                    print(g,key['seed'],k,r['role'],origin,v,len(r['contacts']),r['end'],flush=True)
    sim.play.save(ROOT/f'part-{g}.json.gz',rows)
    print('CPU',process_time()-start)


if __name__=='__main__':
    generate(int(sys.argv[1]))
