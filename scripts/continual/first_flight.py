"""CL735. A public per-view drift estimate updated before each command."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
from . import drift_views as study
from .optical_drift import OpticalDrift
from .identity_gap import Identity
from .rebound_preview import exchange

ROOT=Path('artifacts/cl735_first_flight')
ROLES=('lead','early','sense','both','fixed','cold')
MODES=('roll','slow')


def state(observer):
    return {k:getattr(observer,k) for k in ('vx','vy','early_y')}


def offer(seed,role,mode,swap,model,step):
    observer=OpticalDrift()

    class Observe(Identity):
        def observe(self,row,wrist,now):
            gate=super().observe(row,wrist,now)
            observer.observe(dict(gate=gate,ball=row['ball'],wrist=wrist))
            return gate

    def actor(name,sample):
        sample['drift']=state(observer)
        out=step(name,sample)
        observer.read(out)
        return out
    row=study.play.trial(seed,role,mode,True,model,actor,gate_type=Observe,
                         frequency=1.27 if swap else 1.)
    return dict(row,swap=swap)


def run(i):
    import cv2
    cv2.setNumThreads(1)
    model=study.play.desk.residual.fit(study.play.desk.residual.pairs()[:4],False)
    start=process_time()
    data=[]
    with patch.object(study.play,'rig_for',study.rig_for),study.play.engine('first_flight') as engine:
        for n in range(i,8,4):
            seed=73501+n
            swap=bool(n%2)
            for mode in MODES:
                for role in ROLES:
                    row=offer(seed,role,mode,swap,model,exchange(engine,swap))
                    data.append(row)
                    print(seed,mode,role,[round(h['speed']*1000) for h in row['contacts'][:4]],flush=True)
    study.play.save(ROOT/f'part-{i}.json.gz',data)
    print('CPU',process_time()-start)


if __name__=='__main__':
    run(int(sys.argv[1]))
