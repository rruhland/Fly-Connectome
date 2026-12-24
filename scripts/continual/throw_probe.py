"""CL969. Randomize a teaching release and hold the subsequent task fixed."""
from contextlib import contextmanager
import json
from pathlib import Path
from statistics import median
import sys
from time import process_time
from unittest.mock import patch
import numpy as np

from .fresh_grips import arc,sim,trial,job,PRIOR,policy,target

ROOT = Path('artifacts/cl969_throw_probe')
ROLES = ('reset','minus','plus','adjust_minus','adjust_plus')


def falling(detections):
    grant = next((d['gate'] for d in detections if d['gate']['verified']),None)
    if not grant or not grant.get('continuity') or not grant['continuity'][0]:
        return None
    begin = grant['continuity'][0]['began']
    if begin is None:
        return None
    valid = [(d['gate']['stamp'],*d['ball']) for d in detections if d['ball']]
    radius = median(p[3] for p in valid[:5])
    moving = [p for p in valid if p[0]>=begin]
    for i in range(1,len(moving)-1):
        if moving[i][0]>=grant['stamp'] and moving[i][2]>max(moving[i-1][2],moving[i+1][2]):
            if i<4:
                return None
            t,x,y,_ = np.array(moving[:i]).T
            a = np.column_stack((np.ones(i),t,y))
            coeff,_,rank,_ = np.linalg.lstsq(a,x,rcond=None)
            return float(coeff[1]/radius) if rank==3 else None
    return None


def learn(detections,slope):
    marks = arc.drift.eye.sim_marks(detections)
    full = arc.drift.eye.landmarks(marks)
    drift = 1000*full['drift_r']/full['interval_ms'] if full else arc.estimate(marks)
    incoming = falling(detections)
    return dict(drift=drift,incoming=incoming,original=None if drift is None else drift/slope,
                adjusted=None if drift is None else (drift-(incoming or 0.))/slope)


def offers(g):
    for j in range(2):
        for teach in (True,False):
            idx = 4*g+2*j+int(not teach)
            key = dict(seed=96901+idx,sign=(-1,0,1)[idx%3],flex=bool((g+j)%2),
                       mode='slow' if g%2==0 else 'roll',swap=False)
            yield teach,key,(.74,.83)[(g+int(not teach))%2],float(j*(-1)**g),j


@contextmanager
def launch(speed):
    class Released(sim.play.desk.World):
        def __init__(self,*args):
            super().__init__(*args)
            self.velocity[1] = speed

    with patch.object(sim.play.desk,'World',Released):
        yield


def path(g):
    return ROOT/f'part-{g}.json.gz'


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    cutoff = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    slope = json.loads(PRIOR.read_text())['slope']
    rows = []
    with (job.room.view(g),job.pair.host.delivery(cutoff),patch.object(job,'STATE',trial.prior.STATE),
          job.run.study.control.ceiling.original(job.SCRIPT) as engine):
        for teach,key,level,angle,j in offers(g):
            if teach:
                estimates = {'reset':None}
            cache = {}
            for k in (('minus','plus') if teach else ROLES):
                speed = (-.05 if k=='minus' else .05) if teach else 0.
                estimate = None if teach else estimates[k]
                tag = (speed,target(estimate))
                if tag not in cache:
                    act = policy(engine,g)
                    with launch(speed),job.pair.stream(act) as stream:
                        args = (key,level,angle,j,k,estimate)
                        cache[tag] = job.run.base.issue(args,act,stream,model,59)
                r = cache[tag]
                lesson = learn(r['detections'],slope) if teach else None
                if teach:
                    estimates[k] = lesson['original']
                    estimates['adjust_'+k] = lesson['adjusted']
                rows.append(dict(r,role=k,source=r['role'],estimate=estimate,lesson=lesson))
                print(g,key['seed'],k,estimate,lesson,len(r['contacts']),flush=True)
    sim.play.save(path(g),rows)
    print('CPU',process_time()-start)


if __name__=='__main__':
    generate(int(sys.argv[1]))
