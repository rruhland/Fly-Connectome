"""CL736. Paired rigid and flexible test with measured pitch deviations."""
from dataclasses import replace
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
from . import drift_views as study,exposure_play as play
from .identity_gap import Identity

ROOT=Path('artifacts/cl736_first_repeat')
ROLES=('lead','early','locked')
SIGNS=(0,1,-1)


def rig_for(mode,flex):
    rig,sensor=study.rig_for(mode,True)
    if not flex:
        rig=replace(rig,pitch_gain=0.,blade_gain=0.,mount_gain=0.)
    return rig,sensor


def exchange(engine,sign,swap):
    def step(role,obs):
        return engine(dict(role=role,sign=sign,swap=swap) if role else None,obs)
    return step


def run(i):
    import cv2
    cv2.setNumThreads(1)
    model=play.desk.residual.fit(play.desk.residual.pairs()[:4],False)
    start=process_time()
    data=[]
    with patch.object(play,'rig_for',rig_for),play.engine('first_repeat') as engine:
        for n in range(i,8,4):
            seed,swap=73601+n,i>=2
            for flex in (False,True):
                for sign in SIGNS:
                    for role in ROLES:
                        row=play.trial(seed,role,'slow' if i%2 else 'roll',flex,model,exchange(engine,sign,swap),
                                       gate_type=Identity,frequency=1.27 if swap else 1.)
                        data.append(dict(row,sign=sign,swap=swap))
                        print(seed,flex,sign,role,[round(h['speed']*1000) for h in row['contacts'][:4]],flush=True)
    play.save(ROOT/f'part-{i}.json.gz',data)
    print('CPU',process_time()-start)


if __name__=='__main__':
    run(int(sys.argv[1]))
