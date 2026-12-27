"""CL1805. Synthesize an independent gripper view of the CL1804 falls."""
from dataclasses import asdict,replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import desk_cameras as lens,new_desk as scene,side_realism as util
from . import wrist_streak_component as detector,wrist_streak_pixels as pixels

ROOT = Path('artifacts/cl1805_gripper_line')


class Wrist(scene.Render):
    def __init__(self,s,f):
        import cv2
        self.fall = f
        rng = np.random.default_rng(s.seed+17000)
        u = rng.uniform
        self.rig = lens.Rig(wrist_at=(u(-.017,.017),u(-.22,-.168),u(.024,.06)),
            wrist_aim=(u(-.15,.15),1.,u(.32,.58)),wrist_f=u(213.,281.))
        self.delta = u(.001,.031)
        self.roll = u(-.135,.135)
        frame = lens.Frame(None,np.zeros(3),np.eye(3))
        logical = self.rig.wrist(frame)
        a,b = np.cos(self.roll),np.sin(self.roll)
        logical.axes[:2] = np.array([[a,b],[-b,a]])@logical.axes[:2]
        axes = np.stack([-logical.axes[1],logical.axes[0],logical.axes[2]])
        self.cam = lens.Lens(logical.eye,axes,logical.focal,640,480)
        self.side = s.camera()
        # Use an independently delayed, shorter exposure, ending before the side exposure.
        self.config = replace(s,age=s.age+u(.001,.012),shutter=min(s.shutter,u(.01,.029)),
                power=u(1.25,2.4),gains=tuple(u(.8,1.02,3)),post=0,quality=int(u(71,92)),
                seed=s.seed+17000,light=(-s.light[1],s.light[0],s.light[2]))
        im = lens.background(True)
        lens.paint(im,logical,self.rig,frame)
        self.base = (cv2.rotate(im,cv2.ROTATE_90_CLOCKWISE).astype(np.float32)/255.)**self.config.power
        self.obstacle = np.zeros((480,640),np.uint8)
        self.color = (np.array(f.hue,np.float32)/255.)**self.config.power

    def centers(self,times,kind):
        # Coherent changes use the same world-space displacement at both sensors.
        result = super().centers(times,'genuine' if kind in ('near','far') else kind)
        shift = dict(near=-scene.SHIFT,far=scene.SHIFT).get(kind,0.)
        return result+shift*self.side.axes[2]

    def observe(self,j,t,kind,z):
        import cv2
        stamp = t-self.delta
        raw,label = self.image(j,stamp,kind,z)
        im = cv2.rotate(raw,cv2.ROTATE_90_COUNTERCLOCKWISE)
        mark = detector.component(im)
        center = label['center']
        return dict(stamp=stamp,mark=mark,extent=pixels.extent(im,mark),
                    truth=None if kind=='empty' else [center[1],639-center[0]],
                    r=label['r'],hash=sha256(im.tobytes()).hexdigest())


def generate(seq):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    src = scene.ROOT/f'panel-{seq}.json.gz'
    source = json.loads(gzip.decompress(src.read_bytes()))
    files = [Path(__file__),ROOT/'PROTOCOL.md',src,
             *(Path(m.__file__) for m in (scene,lens,detector,pixels,util))]
    rows = []
    for d in source['rows']:
        s = scene.install(seq,d['g'])
        f = scene.release(seq,d['g'],d['k'])
        w = Wrist(s,f)
        series = []
        for j,t in enumerate(d['stamps']):
            z = w.noise(1000+j)
            kinds = scene.KINDS if j>=len(d['stamps'])-2 else ('genuine',)
            series.append({k:w.observe(j,t,k,z) for k in kinds})
        rows.append(dict(seed=f.seed,series=series,rig=asdict(w.rig),config=asdict(w.config),
                         roll=w.roll,delta=w.delta))
    payload = dict(rows=rows,pins=util.pins(files),cpu=process_time()-start)
    with (ROOT/f'images-{seq}.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(payload,allow_nan=False).encode(),mtime=0))
    print(seq,round(process_time()-start,1),flush=True)


if __name__=='__main__':
    for seq in range(*map(int,sys.argv[1:])):
        generate(seq)
