"""CL724. First-use preview in independent rendered feedback loops."""
from pathlib import Path
import sys
from time import process_time
from . import exposure_play as play
from .identity_gap import Identity

ROOT = Path('artifacts/cl724_rebound_preview')
START, COUNT = 72401, 12
ROLES = ('base','full','constant','reverse','still')


def exchange(engine, swap):
    def step(role, sample):
        return engine(dict(name=role,swap=swap) if role else None, sample)
    return step


def run(index, *, start_seed=START, count=COUNT, roles=ROLES, root=ROOT, name='rebound_preview'):
    import cv2
    cv2.setNumThreads(1)
    model = play.desk.residual.fit(play.desk.residual.pairs()[:4],False)
    start = process_time()
    rows = []
    with play.engine(name) as engine:
        for n in range(index,count,4):
            seed, swap = start_seed+n, bool(n%4>=2)
            for role in roles:
                row = play.trial(seed,role,'moved' if n%2 else 'fast',True,model,exchange(engine,swap),
                                 gate_type=Identity,frequency=1.27 if swap else 1.)
                rows.append(dict(row,swap=swap))
                print(seed,role,[round(1000*h['speed']) for h in row['contacts'][:4]],flush=True)
    play.save(root/f'part-{index}.json.gz',rows)
    print('CPU',process_time()-start)


if __name__=='__main__':
    run(int(sys.argv[1]))
