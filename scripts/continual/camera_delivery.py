"""CL796. Hold camera exposure fixed, isolate cadence and one altered mark."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import early_revision as base

ROOT=Path('artifacts/cl796_camera_delivery')
MODES=('cadence','missing','biased')
sim=base.sim


class LongInterval:
    """Always choose the renderer's .048 inter-frame interval."""
    def random(self):
        return 0.


class Cadence(sim.play.Images):
    def __init__(self,*args):
        super().__init__(*args)
        self.draws[0]=LongInterval()


def alter(kind,previous,current):
    if not previous or not current or current[1]>=previous[1]:
        return current,False
    if kind=='missing':
        return None,True
    assert kind=='biased'
    return (current[0],.5*(current[1]+previous[1]),current[2]),True


def gate(kind):
    class Changed(sim.motor.motion.Identity):
        prev=None
        changed=False

        def observe(self,row,wrist,now):
            before=row['ball']
            if kind in ('missing','biased') and self.allowed and not self.changed:
                row['ball'],self.changed=alter(kind,self.prev,before)
            self.prev=before
            note=super().observe(row,wrist,now)
            if before!=row['ball']:
                note['original']=before
            return note
    return Changed


def path(kind,group):
    if kind=='original':
        return base.path('plain',group)
    return ROOT/f'{kind}-{group}.json.gz'


def run(job):
    import cv2
    cv2.setNumThreads(1)
    kind,group=job
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    start=process_time()
    rows=[]
    cls=Cadence if kind=='cadence' else sim.play.Images
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(base.SCRIPT) as engine, \
            patch.object(sim.play,'Images',cls),patch.object(sim.motor.motion,'Identity',gate(kind)):
        for key,level,j in base.cases(group):
            with patch.object(sim.play.desk,'World',base.law(level)):
                r=sim.motor.offer(key,'plain',model,base.exchange(engine,None))
            rows.append(dict(r,level=level,offer=j))
            print(kind,group,j,r['seed'],len(r['contacts']),flush=True)
    sim.play.save(path(kind,group),rows)
    return process_time()-start


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(run,[(k,g) for g in range(4) for k in MODES])))
