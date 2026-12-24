"""CL872. Common public detections on held images and challenge pairs. No command output."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import local_contrast as study, rebound_power as prior, release_identity_images as render

ROOT = Path('artifacts/cl872_local_contrast')
sim, scene, host = prior.sim,render.scene,prior.donor.pair.host
POS = ('drop','retreat','nudge','occluded')
NEG = ('still','carry','gravity','hidden','slip','near','swap10','swap30','swap50','swap70')
TWIN = 'swap0'
SEEDS = range(87201,87209)


class Views:
    def __init__(self):
        self.actors = {k:study.Shadow(k) for k in study.METHODS}
        self.frames = []

    def step(self,row,wrist,now):
        notes = {k:v.observe(row,wrist,now) for k,v in self.actors.items()}
        d = dict(gate=notes['original'],ball=row['ball'],wrist=wrist,face=row['face'])
        self.frames.append(d)
        return d

    def record(self):
        return dict(frames=self.frames,roles={k:v.record() for k,v in self.actors.items()})


def historic(g,model,engine):
    results = []
    for source,role in ((prior,'plain'),(prior.donor,'broad')):
        for r in sim.play.read(source.path(g)):
            if r['role']!=role:
                continue
            seed = r['seed']
            onset = next((t['i'] for t in r['trace'] if t['started']),None)
            last = 9 if onset is None else onset
            case = Views()
            with (source.room.view(g),prior.run.panel.study.ready.prepared(r['angle'],r['level'],r['prefix'])):
                rig,sensor = sim.motor.prior.rig_for(r['mode'],r['flex'])
                world = sim.play.desk.World(rig,seed,'drop')
                images = sim.play.Images(rig,sensor,seed,model)
                # Use the archived commands to reconstruct the pre-activation scene.
                start = prior.donor.bind(engine,g,'broad')
                key = {k:r[k] for k in ('sign','swap','seed','flex','mode')}
                prefix = prior.run.panel.study.start(start,key,r['estimate'])
                assert prefix == r['prefix']
                for t in r['trace']:
                    i = t['i']
                    for row,wrist in images.read(i/30,world.sample):
                        case.step(row,wrist,i/30)
                    if i==last:
                        break
                    assert not t['started']
                    obs = t['obs']
                    if i==-15:
                        d = next(d for c,d in source.room.jobs(g) if c[0]['seed']==seed)
                        obs = dict(obs,delay=d[1]*.001)
                    out = engine(None,obs)
                    assert out['issued']==t['issued']
                    world.advance(i,out['steps'])
            seen = [d for d in r['detections'] if d['gate']['read']<=last/30]
            assert json.loads(json.dumps(case.frames))==seen,seed
            assert case.actors['original'].first==(None if onset is None else onset/30)
            results.append(dict(seed=seed,kind='drop' if r['level'] else 'carry',
                                deadline=r['contacts'][0]['time'] if r['contacts'] else None,**case.record()))
    return results


def fresh(seed,kind,model):
    j = seed-87201
    g = (j+j//4)%4
    wall,polygon = scene.wall,scene.OPTICS.polygon
    def backdrop(lens,room):
        if not j&2:
            return wall(lens,room)
        return np.stack([wall(lens,room+i)[:,:,i] for i in range(3)],axis=2)
    def draw(image,points,color):
        if j&4 and color==(108,126,154):
            color = (129,129,129)
        polygon(image,points,color)
    offer = render.Offer(seed,kind)
    views = Views()
    digests = [sha256(),sha256()]
    def overlay(k,t,img):
        offer.overlay(k,t,img)
        digests[k].update(img.tobytes())
    with (scene.view(g,8720+3*j),patch.object(scene,'wall',backdrop),
          patch.object(scene.OPTICS,'polygon',draw),
          patch.object(scene.OPTICS,'paint',offer.paint(scene.OPTICS.paint))):
        rig,sensor = sim.motor.prior.rig_for(('roll','slow')[j%2],True)
        offer.rig = rig
        images = sim.play.Images(rig,sensor,seed,model)
        for i in range(-15,15):
            for row,wrist in images.read(i/30,offer.sample,overlay):
                views.step(row,wrist,i/30)
    return dict(seed=seed,kind=kind,gray=bool(j&4),color=bool(j&2),deadline=offer.deadline(kind),
                digests=[d.hexdigest() for d in digests],**views.record())


def task(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4], False)
    cost = json.loads(host.CAL.read_text())['cutoff_ms']
    with host.delivery(cost):
        if g < 4:
            with sim.play.engine(prior.donor.SCRIPT) as engine:
                data = historic(g,model,engine)
        else:
            seed = SEEDS[g-4]
            data = [fresh(seed,k,model) for k in (*POS,*NEG,TWIN)]
            assert data[0]['digests']==data[-1]['digests']
            assert data[0]['frames']==data[-1]['frames']
    print(g,len(data),flush=True)
    return data,process_time()-start


if __name__=='__main__':
    start = process_time()
    with ProcessPoolExecutor(4) as pool:
        rows,cpu = zip(*pool.map(task,range(4+len(SEEDS))))
    sim.play.save(ROOT/'panel.json.gz',dict(archive=sum(rows[:4],[]),fresh=sum(rows[4:],[])))
    print('CPU',sum(cpu)+process_time()-start)
