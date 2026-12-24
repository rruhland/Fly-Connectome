"""CL841. Observe the original empty Ready motions with two independently moving parts."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import crossed_desk as panel, excess_motion as motion

ROOT=Path('artifacts/cl841_wrist_rebound')
BANK=Path('artifacts/cl758_table_tool/prior.json')
desk=panel.sim.play.desk


def capture(w,rig,sensor,wrist,seed):
    from .desk_marks import black_face
    def sample(t):
        return replace(w.sample(t),ball=None,fingers=None)
    camera=desk.optics.Stream(rig,sensor,wrist,seed)
    rng=np.random.default_rng(seed+400000)
    phase=rng.uniform(0,.025)
    obs=[]
    for i in range(-8,29):
        stamp=i/30+phase+rng.uniform(-.001,.001)
        assert sensor.exposure(stamp-1.5)[-1]<-.5
        image=camera.image(stamp-1.5,sample)
        camera.index+=1
        center,shape=black_face(image)
        mark=None if center is None else [*center,*np.sqrt(np.linalg.eigvalsh(shape))]
        obs.append([stamp,mark])
    return obs


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    rows=[]
    with panel.view(g):
        for r in panel.sim.play.read(panel.path(g)):
            if r['role']!='body':
                continue
            prefix=r['prefix']
            q=motion.native.logs.counts(np.array([t['measured'][1:4] for t in prefix['prep']]))
            with panel.study.ready.prepared(r['angle'],r['level'],prefix):
                base,sensor=panel.sim.motor.prior.rig_for(r['mode'],True)
                w=desk.World(base,r['seed'],'drop')
                obs={}
                for blade in (0,1):
                    # Only the wrist lens depends on its mount. Reuse the side
                    # observations verbatim when its simulated optics agree.
                    rig=replace(base,blade_gain=base.blade_gain*blade)
                    obs[f'side{blade}']=capture(w,rig,sensor,False,r['seed']+410000)
                    for mount in (0,1):
                        rig2=replace(rig,mount_gain=base.mount_gain*mount,pitch_gain=base.pitch_gain*mount)
                        obs[f'wrist{blade}{mount}']=capture(w,rig2,sensor,True,r['seed']+420000)
                rows.append(dict(seed=r['seed'],wait=r['level'] is None,mode=r['mode'],angle=r['angle'],
                                 initial_flex=r['flex'],age=sensor.age,q=q.tolist(),origin=prefix['origin'],obs=obs))
            print(g,r['seed'],flush=True)
    return rows,process_time()-start


def main():
    hashes={}
    expected=json.loads((panel.ROOT/'results.json').read_text())['hashes']
    for g in range(6):
        p=panel.path(g)
        hashes[str(p)]=sha256(p.read_bytes()).hexdigest()
        assert hashes[str(p)]==expected[str(p)]
    hashes[str(BANK)]=sha256(BANK.read_bytes()).hexdigest()
    with ProcessPoolExecutor(3) as pool:
        records,cpu=zip(*pool.map(generate,range(6)))
    d=dict(rows=sum(records,[]),hashes=hashes,lever=motion.source_parameters()['lever'])
    panel.sim.play.save(ROOT/'frames.json.gz',d)
    print('CPU',sum(cpu))


if __name__=='__main__':
    main()
