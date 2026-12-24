"""CL964. Transfer an empirical motor response and learn tool bias from drops."""
from pathlib import Path
import json
import sys
from time import process_time

from . import drop_drift as drift, shaft_learning as trial, learned_ready, ready_replication

ROOT = Path('artifacts/cl964_drift_ready')
PRIOR = ROOT/'slope.json'
ROLES = ('broad','locked','reset')
job, sim = trial.job, trial.job.sim


def speed(row):
    marks = drift.eye.sim_marks(row['detections'])
    label = drift.eye.landmarks(marks)
    return None if not label else label['drift_r']*1000/label['interval_ms']


def train():
    pairs = []
    for root in (learned_ready.ROOT, ready_replication.ROOT):
        for g in range(4):
            before,after = [sim.play.read(root/f'{k}-{g}.json.gz') for k in ('reset','online')]
            for a,b in zip(before,after,strict=True):
                assert a['seed']==b['seed']
                x = sum(b['prefix']['origin'])-sum(a['prefix']['origin'])
                u,v = speed(a),speed(b)
                if x and u is not None and v is not None:
                    pairs.append([a['seed'],x,v-u])
    slope = sum(x*y for _,x,y in pairs)/sum(x*x for _,x,y in pairs)
    assert slope>0
    return dict(pairs=pairs,slope=slope)


class Memory:
    def __init__(self,role,slope):
        self.slope = slope
        self.role = role
        self.estimate = None

    def update(self,origin,v):
        if v is None or self.role=='reset' or (self.role=='locked' and self.estimate is not None):
            return self.estimate
        self.estimate = v/self.slope-sum(origin)
        return self.estimate


def offers(g):
    for j in range(7):
        i = j-int(j>3)
        key = dict(seed=96401+7*g+j, sign=(0,1,-1)[(g+j)%3], flex=bool((i+g)%2),
                   mode='slow' if g%2==0 else 'roll', swap=False)
        angle = 2.25*(-1)**(g+int(j>3))
        yield key, None if j==3 else (.74,.83)[(i+g//2)%2], angle, j


def policy(engine,g):
    delay = .050

    def send(header,sample):
        nonlocal delay
        if header is None and delay is not None:
            sample = dict(sample,delay=delay)
            delay = None
        return engine(header,sample)
    return trial.bind(send,g,'broad')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    cutoff = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    memory = {k:Memory(k,json.loads(PRIOR.read_text())['slope']) for k in ROLES}
    rows = []
    from unittest.mock import patch
    with (job.room.view(g), job.pair.host.delivery(cutoff), patch.object(job,'STATE',trial.prior.STATE),
          job.run.study.control.ceiling.original(job.SCRIPT) as engine):
        for key,level,angle,j in offers(g):
            with job.run.exposure_cache.shared():
                for k,m in memory.items():
                    controller = policy(engine,g)
                    with job.pair.stream(controller) as act:
                        args = (key,level,angle,j,k,m.estimate)
                        r = job.run.base.issue(args,controller,act,model,59 if level is None else 239)
                    v = speed(r)
                    rows.append(dict(r,drift=v,after=m.update(r['prefix']['origin'],v)))
                    print(g,key['seed'],k,r['estimate'],v,len(r['contacts']),r['end'],flush=True)
    sim.play.save(path(g),rows)
    print('CPU',process_time()-start)


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        d = train()
        PRIOR.write_text(json.dumps(d,allow_nan=False)+'\n')
        print(len(d['pairs']),d['slope'])
    else:
        generate(int(sys.argv[1]))
