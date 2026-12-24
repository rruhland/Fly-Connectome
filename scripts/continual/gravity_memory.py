"""CL801. Relearn image vertical across tools without a supplied horizon."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import visual_level as old, drift_views

ROOT=Path('artifacts/cl801_gravity_memory')
panel,sim=old.panel,old.sim
ROLLS=(-9.,3.,11.,-4.)


class Flight(old.Vertical):
    def __init__(self,memory=(0.,0.)):
        super().__init__(memory)
        self.flying=False

    def observe(self,obs):
        for p in obs['samples']:
            if not self.flying:
                before=self.prev
                self.prev=p
                if (not obs['allowed'] or not p or not before or p['t']-before['t']>.085
                    or p['vz']<=0 or p['vz']-before['vz']<=.65):
                    continue
                self.flying=True
                self.prev=None
            self.receive(p)


def cases(group):
    angles=(2.5,0.,-2.5)
    for j,idx in enumerate((0,1,1,2,0,2,0)):
        key=next(panel.base.base.cases(group))[0]
        key=dict(key,seed=80101+7*group+j,sign=(0,1,-1)[(j+group)%3])
        angle=angles[(group+idx)%3]
        yield key,(.70,.82)[(j+group)%2],angle,j
        if j==2:
            yield dict(key,seed=80129+group),None,angle,None


@contextmanager
def optics(group):
    original=sim.motor.prior.rig_for
    shift=(-.032,.018,.035,-.017)[group]
    class Moved(drift_views.Shift):
        def table(self):
            return drift_views.roll(super().table(),ROLLS[group]-6.)
        def wrist(self,frame):
            return drift_views.roll(super().wrist(frame),(5.,-4.,8.,-7.)[group])

    def rig_for(mode,flex):
        rig,sensor=original(mode,flex)
        r=Moved(**vars(rig))
        return replace(r,table_at=(.518,shift,.171),table_aim=(-1.,-shift/.518,-.115),
                       table_f=(513.,552.,530.,558.)[group],
                       wrist_at=(shift/3,-.20,.053),wrist_f=(264.,245.,262.,249.)[group]),sensor
    with patch.object(sim.motor.prior,'rig_for',rig_for):
        yield


def path(group):
    return ROOT/f'stream-{group}.json.gz'


def run(group):
    import cv2
    cv2.setNumThreads(1)
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    start=process_time()
    rows=[]
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(panel.base.SCRIPT) as engine,optics(group):
        for key,level,angle,j in cases(group):
            with panel.mount(angle,level):
                r=sim.motor.offer(key,'plain',model,panel.base.exchange(engine,None))
            rows.append(dict(r,angle=angle,level=level,offer=j))
            print(group,j,r['seed'],len(r['contacts']),flush=True)
    sim.play.save(path(group),rows)
    return process_time()-start


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(run,range(4))))
