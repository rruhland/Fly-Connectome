"""CL745. Use CL743 delayed face observations on unannounced switches."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
from . import first_flight as motion, first_repeat as old, exposure_play as play

ROOT=Path('artifacts/cl745_tool_control')
ROLES=('early','encoder','online','reset','frozen')


def conditions(history,j):
    return dict(seed=74501+history*6+j,mode='slow' if (j+history//2)%2 else 'roll',
                flex=bool(history%2)^(2<=j<4),swap=bool(history//2)^(2<=j<4),
                sign=old.SIGNS[(j+history)%3])


def exchange(engine,seed_info,memory):
    def step(name,obs):
        header=dict(role=name,swap=seed_info['swap'],sign=seed_info['sign'],memory=memory)
        return engine(header if name else None,obs)
    return step


def offer(key,role,model,engine,memory):
    observer=motion.OpticalDrift()
    marks=[]

    class Observe(motion.Identity):
        def observe(self,row,wrist,now):
            gate=super().observe(row,wrist,now)
            observer.observe(dict(gate=gate,ball=row['ball'],wrist=wrist))
            marks.append([row['stamp'],row['face']])
            return gate

    step=exchange(engine,key,memory)
    index=-15

    def actor(name,sample):
        nonlocal index
        sample.update(now=index/30,frames=marks.copy(),drift=motion.state(observer))
        index+=1
        marks.clear()
        out=step(name,sample)
        observer.read(out)
        return out
    row=play.trial(key['seed'],role,key['mode'],key['flex'],model,actor,gate_type=Observe,
                   frequency=1.27 if key['swap'] else 1.)
    return dict(row,sign=key['sign'],swap=key['swap'],memory=engine('save',{}))


def run(i):
    import cv2
    cv2.setNumThreads(1)
    model=play.desk.residual.fit(play.desk.residual.pairs()[:4],False)
    start=process_time()
    data=[]
    memory={}
    with patch.object(play,'rig_for',old.rig_for),play.engine('face_policy') as engine:
        for j in range(6):
            key=conditions(i,j)
            for role in ROLES:
                row=offer(key,role,model,engine,memory.get(role))
                memory[role]=row['memory']
                data.append(row)
                print(key['seed'],key['flex'],role,[round(h['speed']*1000) for h in row['contacts'][:4]],flush=True)
    play.save(ROOT/f'part-{i}.json.gz',data)
    print('CPU',process_time()-start)


if __name__=='__main__':
    run(int(sys.argv[1]))
