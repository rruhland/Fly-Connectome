"""CL990. Paired stationary exposure histories, entirely offline."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from time import process_time

from . import visual_updates as source, separation_panel as panel, identity_gap
from .cross_view import sim,job,view,unseen_mount

ROOT = Path('artifacts/cl990_descent_shape')


def generate(slot):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    g = 2
    (key,level,angle,j),place,wrist,offset = list(source.offers(g))[1]
    assert key['seed']==98924 and level is None
    body = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    records = []
    with job.pair.host.delivery(cost),view(g,key,place,wrist,offset),unseen_mount.mount(angle,None):
        rig,sensor = sim.motor.prior.rig_for(key['mode'],key['flex'])
        for seed in range(99001+slot,99017,4):
            for acquisition in (98924,seed):
                for kind in ('carry','drop'):
                    offer = panel.Offer(seed,kind)
                    def sample(t):
                        return replace(offer.sample(t),rotation=unseen_mount.rotation(angle))
                    guard = identity_gap.Identity()
                    images = sim.play.Images(rig,sensor,acquisition,body)
                    frames = []
                    for i in range(-15,13):
                        for row,wrist_frame in images.read(i/30,sample):
                            gate = guard.observe(row,wrist_frame,i/30)
                            frames.append(dict(gate=gate,ball=row['ball'],wrist=wrist_frame,face=row['face']))
                            if gate['verified']:
                                break
                        if guard.allowed:
                            break
                    records.append(dict(seed=seed,acquisition=acquisition,kind=kind,
                                        deadline=float(offer.arrival),frames=frames))
    return records,process_time()-start


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        batches = list(pool.map(generate,range(4)))
    sim.play.save(ROOT/'frames.json.gz',[r for batch,_ in batches for r in batch])
    print('CPU',sum(elapsed for _,elapsed in batches))
