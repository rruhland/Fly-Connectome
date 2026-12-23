"""CL729. Perturb the simulated arm only, preserving both camera feedback paths."""
from pathlib import Path
import sys
from time import process_time
from . import exposure_play as play
from .identity_gap import Identity

ROOT = Path('artifacts/cl729_recorded_motion')
ROLES = ('base','lead')
SIGNS = (0,1,-1)


def exchange(engine, polarity):
    def step(role,sample):
        return engine(dict(name=role,polarity=polarity) if role else None,sample)
    return step


def run(index):
    import cv2
    cv2.setNumThreads(1)
    model = play.desk.residual.fit(play.desk.residual.pairs()[:4],False)
    start, rows = process_time(),[]
    with play.engine('recorded_motion') as engine:
        for n in range(index,8,4):
            seed = 72901+n
            for flex in (False,True):
                for role in ROLES:
                    for sign in SIGNS:
                        row = play.trial(seed,role,'moved' if n%2 else 'fast',flex,model,exchange(engine,sign),
                                         gate_type=Identity)
                        rows.append(dict(row,sign=sign))
                        print(seed,flex,role,sign,[round(h['speed']*1000) for h in row['contacts'][:3]],flush=True)
    play.save(ROOT/f'part-{index}.json.gz',rows)
    print('CPU',process_time()-start)


if __name__=='__main__':
    run(int(sys.argv[1]))
