"""CL857. Estimate the effective cutoff after the side frame's host timestamp."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
from time import process_time
from unittest.mock import patch
from . import desk_landmarks, response_recall as run

ROOT=Path('artifacts/cl857_host_delivery')
CAL=ROOT/'calibration.json'
OPTICAL=desk_landmarks.DESK
READS=OPTICAL.replace('optical.csv','readings.csv')
sim=run.sim
Images=sim.play.Images


def calibrate():
    hashes={}
    def rows(key):
        data=subprocess.check_output(['git','show',key])
        hashes[key]=sha256(data).hexdigest()
        return list(csv.DictReader(data.decode().splitlines()))
    readings,frames=rows(READS),rows(OPTICAL)
    events=[]
    for i in range(51,59):
        reads=[float(t['read_ms']) for t in readings if int(t['id'])==i]
        assert reads[0]==0 and sorted(set(reads))==reads
        for t in frames:
            if int(t['id'])!=i or float(t['read_ms'])<=0:
                continue
            stamp,now=map(float,(t['frame_ms'],t['read_ms']))
            k=reads.index(now)
            events.append(dict(activation=i,stamp=stamp,now=now,low=reads[k-1]-stamp,high=now-stamp))
    def bounds(g):
        return max(t['low'] for t in g),min(t['high'] for t in g)
    first=[t for t in events if t['activation']<=54]
    later=[t for t in events if t['activation']>54]
    lo,hi=bounds(first)
    assert 0<=lo<hi
    cutoff=(lo+hi)/2.
    def grade(g):
        def success(cost):
            return sum(t['low']<cost<=t['high'] for t in g)
        return dict(n=len(g),bounds=list(bounds(g)),stamp_to_read=median(t['high'] for t in g),
                    fitted=success(cutoff),original=success(9.),zero=success(0.))
    result=grade(later)
    return dict(cutoff_ms=cutoff,first=grade(first),later=result,hashes=hashes,events=events,
                passed=result['fitted']>max(.95*result['n'],result['original']))


@contextmanager
def delivery(cost_ms):
    assert 0<=cost_ms<=9
    class Timed(Images):
        def read(self,now,sample,overlay=None):
            # Advance only the wrist to its ordinary availability deadline.
            t=self.times[0]
            self.times[0]=float('inf')
            try:
                yield from super().read(now,sample,overlay)
            finally:
                self.times[0]=t
            # Advance the side queue by the change in the cost allowance.
            # All original frame stamps and sampled exposures stay untouched.
            t=self.times[1]
            self.times[1]=float('inf')
            try:
                yield from super().read(now+(9-cost_ms)*.001,sample,overlay)
            finally:
                self.times[1]=t
    with patch.object(sim.play,'Images',Timed):
        yield


def path(g):
    return ROOT/f'part-{g}.json.gz'


def jobs(g):
    return [(case,d) for group,case,d in run.tasks(g//3) if group==g]


def issue(g):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    cfg=json.loads(CAL.read_text())
    assert cfg['passed']
    batch=jobs(g)
    reference=iter(r for r in sim.play.read(run.path(g//3,0)) if r['role']=='play' and (r['seed']-85401)//3==g)
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    rows=[]
    deliveries=(d for _,d in batch for _ in range(2))
    with run.view(g),run.study.control.calibrated_engine(run.SCRIPT,deliveries) as engine:
        for case,d in batch:
            orig=next(reference)
            with run.exposure_cache.shared():
                for cost in (9.,cfg['cutoff_ms']):
                    with delivery(cost):
                        args=run.arguments(case,'play')
                        r=run.base.issue(args,run.bind(engine,g,'play',[]),engine,model,59)
                    if cost==9.:
                        assert json.loads(json.dumps(r,allow_nan=False))==orig
                    else:
                        rows.append(r)
            print(g,r['seed'],flush=True)
    sim.play.save(path(g),rows)
    return process_time()-start


if __name__=='__main__':
    start=process_time()
    d=calibrate()
    CAL.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    print(d['first'],d['later'],d['cutoff_ms'],flush=True)
    if d['passed']:
        with ProcessPoolExecutor(4) as pool:
            print('CPU',sum(pool.map(issue,range(6)))+process_time()-start)
