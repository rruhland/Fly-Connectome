"""CL1225. From delivered raw side-camera images to a passive rebound estimate."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from statistics import median,mean
from time import process_time
import subprocess

import cv2
import numpy as np
from . import passive_view as app,desk_cameras as optics,frame_space_score as earlier

ROOT = Path('artifacts/cl1225_passive_view')
LEVEL = (.57,.66,.76)


def sequence(g):
    rng = np.random.default_rng(1225000+g)
    u = rng.uniform
    d,y,z = u(.51,.65),u(-.04,.04),u(.16,.20)
    pose = optics.Rig(table_at=(d,y,z),table_aim=(-1.,-y/d,-.08),table_f=u(495,595))
    lens = earlier.tilt(earlier.drift_views.roll(pose.table(),u(-7,7)),u(-3,3))
    class External(optics.Rig):
        def table(self):
            return lens
    rig = External(**vars(pose))
    fps = (25,30,40,30)[g%4]
    sensor = optics.Sensor(gain=u(.8,1.),quality=int(u(73,96)),shutter=u(.010,min(.031,1/fps)),
                           age=u(.032,.06),samples=5)
    blade = optics.Frame(None,np.zeros(3),earlier.unseen_mount.rotation(u(-4,4)))
    n = blade.rotation[:,2]
    for j in range(6):
        level = LEVEL[(g+int(g>=6 and j>=2))%3]
        seed = 1225000+g*10+j
        cam = optics.Stream(rig,sensor,False,seed)
        launch = np.array([u(-.01,.01),u(-.01,.01),u(.213,.311)])
        drift = np.array([u(-.025,.025),u(-.04,.04) if j!=5 else .56,0.])
        release = .29+u(0,1/fps)
        a,b = 9.81*n[2]/2,n@drift
        fall = (b+sqrt(b*b+4*a*(n@launch-.026)))/(2*a)
        approach = drift-9.81*fall*optics.UP
        velocity = approach-(1+level)*(n@approach)*n
        hit = launch+fall*drift-4.905*fall**2*optics.UP
        assert bool(np.linalg.norm(hit-.026*n)>.076)==(j==5)
        def sample(stamp):
            t = stamp-release
            if j==4 or t<=0:
                return replace(blade,ball=launch,fingers=launch)
            if t<fall or j==5:
                ball = launch+t*drift-4.905*t**2*optics.UP
            else:
                dt = t-fall
                ball = hit+dt*velocity-4.905*dt**2*optics.UP
            return replace(blade,ball=ball if ball[2]>-.05 else None)
        stop = release+fall+sensor.age+velocity[2]/9.81+.08
        frames = [cam.image(i/fps,sample) for i in range(int(stop*fps)+1)]
        yield dict(seed=seed,level=level,fps=fps,case='drop' if j<4 else 'hold' if j==4 else 'miss',
                   expected=float(velocity[2]/(-approach[2])),j=j,g=g),frames


def trial(g):
    start = process_time()
    cv2.setNumThreads(1)
    history = app.History()
    rows = []
    for sample,frames in sequence(g):
        result = history.observe(app.track(frames))
        row = dict(sample,result=result)
        if g==0 and sample['j']<2:
            path = ROOT/f"side-{sample['j']}.mp4"
            subprocess.run(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','640x480',
                            '-r',str(sample['fps']),'-i','pipe:0','-c:v','libx264','-threads','1',
                            '-pix_fmt','yuv420p','-movflags','+faststart',str(path)],
                           input=b''.join(frame.tobytes() for frame in frames),check=True)
        rows.append(row)
    return rows,process_time()-start


def grade(rows):
    valid = [r for r in rows if r['case']=='drop' and 'ratio' in r['result']]
    accepted = [r['seed'] for r in rows if r['case']!='drop' and 'ratio' in r['result']]
    def summary(v):
        def err(k):
            return abs(k['result']['ratio']-k['expected'])
        if not v:
            return dict(n=0)
        return dict(n=len(v),median=median(map(err,v)),worst=max(map(err,v)),
                    **{k:mean(abs(r['result'][k]-r['result']['observed']) for r in v)
                       for k in ('frozen','latest','predicted')})
    scores = dict(all=summary(valid),first=summary([r for r in valid if r['j']==0]),
                  later=summary([r for r in valid if r['j'] and r['g']<6]),
                  switched=summary([r for r in valid if r['g']>=6 and r['j']==2]),
                  repeat=summary([r for r in valid if r['g']>=6 and r['j']==3]))
    return dict(scores=scores,negatives=accepted,passed=not accepted and len(valid)>=36 and scores['all']['median']<.045)


def main():
    start = process_time()
    with ProcessPoolExecutor(4) as pool:
        groups,cpu = zip(*pool.map(trial,range(12)))
    rows = sum(groups,[])
    examples = sorted(ROOT.glob('side-*.mp4'))
    decoded = app.review(examples)
    old = earlier.ROOT/'results.json'
    files = {Path(__file__),Path(app.__file__),Path(app.view.__file__),Path(app.view.marks.__file__),
             Path(optics.__file__),ROOT/'PROTOCOL.md',*examples,old,*map(Path,json.loads(old.read_text())['pins'])}
    result = grade(rows)
    print(result,decoded)
    result.update(rows=rows,decoded=decoded,cpu=sum(cpu)+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
