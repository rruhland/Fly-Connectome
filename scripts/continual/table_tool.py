"""CL758. Apply archived table commands to unfamiliar simulated tools, without a ball."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sys
from time import process_time
import numpy as np

from . import exposure_play as play, desk_cameras as optics

ROOT=Path('artifacts/cl758_table_tool')
STEP=360/4096
SETTINGS=((.45,.8),(0.,1.),(.85,1.12),(.32,1.45))


def source(i):
    return Path(f'artifacts/cl636_action_sense/case-{i}.json.gz')


def commands(row):
    u=np.asarray(row['u'][7][:row['steps'][7]])
    assert u.shape[1]==5 and np.abs(u).max()<=.8
    ref=np.zeros(5)
    for _ in range(7):
        yield ref.tolist()
    for j in range(0,len(u),2):
        delta=np.floor(u[j:j+2].sum(axis=0)*5+.5)
        ref=np.clip(ref+delta,-34,34)
        yield (ref*STEP).tolist()
    for _ in range(10):
        yield (ref*STEP).tolist()


def capture(step,i,k,row):
    from .desk_marks import black_face
    gain,freq=SETTINGS[i]
    rig=replace(optics.Rig(),blade_gain=gain)
    seed=75800+i*8+k
    world=play.desk.World(rig,seed,'empty')
    world.times[0]=0.  # Resting prehistory covers all negative exposure times.
    world.flex.omega*=freq
    stream=optics.Stream(rig,replace(optics.Sensor(),age=.05),False,seed)
    phase=np.random.default_rng(seed).uniform(.010,.032)
    def sample(t):
        return replace(world.sample(t),ball=None,fingers=None)
    reads=[]
    for j,u in enumerate(commands(row)):
        now=j/30
        stamp=now-phase
        image=stream.image(stamp,sample)
        stream.index+=1
        center,shape=black_face(image)
        mark=None if center is None else [*center,float(np.sqrt(np.linalg.eigvalsh(shape)[-1]))]
        header=dict(sign=0,swap=bool(k%2))
        out=step(header if j==0 else None,u)
        q=np.floor(np.asarray(out['measured'][1:4])/STEP+.5)*STEP
        reads.append(dict(now=now,q=q.tolist(),frames=[[stamp,mark]],u=u[1:4]))
        world.advance(j,out['steps'])
    assert not world.hits
    return dict(id=row['id'],leg=row['leg'],reads=reads)


def run(i):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    p=source(i)
    with play.engine('crossing_room') as step:
        records=[capture(step,i,k,row) for k,row in enumerate(play.read(p)['rows'][:8])]
    play.save(ROOT/f'part-{i}.json.gz',dict(source=sha256(p.read_bytes()).hexdigest(),records=records))
    print('CPU',process_time()-start)


if __name__=='__main__':
    run(int(sys.argv[1]))
