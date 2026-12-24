"""CL828. First-drop stress with original and normalized desk responses."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import scene_vertical as scene

ROOT=Path('artifacts/cl828_drive_gain')
SCRIPT='drive_gain'
ROLES=('normalized','learn','frozen','empty')
sim=scene.sim


def cases(g):
    for j in range(4):
        key=dict(seed=82813+g if j==3 else 82801+3*g+j,sign=(0,1,-1)[(j+2*g)%3],
                 flex=g>=2,mode='slow' if g in (1,2) else 'roll',swap=False)
        angle=(-2.5,0.,2.5)[(j+g)%3]
        level=None if j==3 else (.70,.79,.83)[(2*j+g)%3]
        yield key,level,angle,j


def path(g):
    return ROOT/f'part-{g}.json.gz'


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    rows=[]
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(SCRIPT) as engine,scene.view(g,20+g):
        for key,level,angle,j in cases(g):
            with scene.panel.mount(angle,level):
                for role in ROLES:
                    r=sim.motor.offer(key,role,model,engine)
                    rows.append(dict(r,level=level,angle=angle,offer=j))
            print(g,j,key['seed'],flush=True)
    sim.play.save(path(g),rows)
    return process_time()-start


if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:
        print('CPU',sum(pool.map(generate,range(4))))
