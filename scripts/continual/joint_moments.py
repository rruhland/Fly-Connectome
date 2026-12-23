"""CL739. Test a coupled movement readout against the public camera loop."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
from . import first_flight as motion, first_repeat as old, exposure_play as play

ROOT=Path('artifacts/cl739_joint_moments')
ROLES=('early','online','frozen','broken')


def offer(seed,role,mode,flex,swap,sign,model,engine):
    observer=motion.OpticalDrift()

    class Observe(motion.Identity):
        def observe(self,row,wrist,now):
            gate=super().observe(row,wrist,now)
            observer.observe(dict(gate=gate,ball=row['ball'],wrist=wrist))
            return gate

    step=old.exchange(engine,sign,swap)

    def actor(name,sample):
        sample['drift']=motion.state(observer)
        out=step(name,sample)
        observer.read(out)
        return out
    row=play.trial(seed,role,mode,flex,model,actor,gate_type=Observe,frequency=1.27 if swap else 1.)
    return dict(row,swap=swap,sign=sign)


def conditions(n):
    return ('slow' if n%2 else 'roll', (n%4)>=2, 1 if n<4 else -1)


def run(i):
    import cv2
    cv2.setNumThreads(1)
    model=play.desk.residual.fit(play.desk.residual.pairs()[:4],False)
    start=process_time()
    data=[]
    with patch.object(play,'rig_for',old.rig_for),play.engine('joint_moments') as engine:
        for n in range(i,8,4):
            seed=73901+n
            mode,swap,sign=conditions(n)
            for flex in (False,True):
                for role in ROLES:
                    row=offer(seed,role,mode,flex,swap,sign,model,engine)
                    data.append(row)
                    print(seed,flex,role,[round(h['speed']*1000) for h in row['contacts'][:4]],flush=True)
    play.save(ROOT/f'part-{i}.json.gz',data)
    print('CPU',process_time()-start)


if __name__=='__main__':
    run(int(sys.argv[1]))
