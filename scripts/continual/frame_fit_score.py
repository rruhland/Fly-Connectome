"""CL1200. Compare moving the camera farther away with angle-only framing."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import cv2
import numpy as np
from . import frame_fit as tool,frame_space_score as study
from .frame_space_score import optics,drift_views

ROOT = Path('artifacts/cl1200_frame_fit')
MODES = ('original','angle','up','distance','fit')


def setup(i):
    seed = 1200000+i
    rng = np.random.default_rng(seed)
    u = rng.uniform
    d,y,z = u(.42,.61),u(-.055,.055),u(.145,.20)
    pitch,roll = u(-7,10),u(-11,11)
    rig = optics.Rig(table_at=(d,y,z),table_aim=(-1.,-y/d+u(-.035,.035),u(-.14,-.08)),
                     table_f=u(490,610),wrist_at=(u(-.015,.015),u(-.21,-.18),u(.039,.057)),
                     wrist_aim=(u(-.07,.07),1.,u(.35,.5)),wrist_f=u(231,269))
    side = study.tilt(drift_views.roll(rig.table(),roll),pitch)
    sensor = optics.Sensor(gain=u(.76,1.03),quality=int(u(73,96)),samples=1)
    blade = optics.Frame(None,np.zeros(3),study.unseen_mount.rotation(u(-6,6)))
    poses = [replace(blade,ball=p,fingers=p) for p in
             [np.r_[rng.uniform(-.014,.014,2),h] for h in (u(.21,.26),u(.31,.35))]]
    return seed,rig,side,sensor,blade,poses,u(-.55,.55),u(.88,1.12)


def moved(lens,back,delta):
    return study.tilt(replace(lens,eye=lens.eye-back*.001*lens.axes[2]),delta)


def trial(i):
    seed,rig,lens,sensor,blade,poses,scatter,scale = setup(i)
    def photo(j,pose,view):
        class External(optics.Rig):
            def table(self):
                return view
        return study.still(External(**vars(rig)),sensor,seed+1000*j,pose)
    def wrist(j,pose):
        # Gripper orientation is independent of how the paddle was taped on.
        f = replace(pose,rotation=np.eye(3))
        stream = optics.Stream(rig,sensor,True,seed+1000*j+254)
        pic = cv2.rotate(stream.image(0.,lambda _:f),cv2.ROTATE_90_CLOCKWISE)
        return bool(tool.angle.held_view.inspect([pic],True)['counts']['ball'])
    wrist_ok = [wrist(j,p) for j,p in enumerate(poses)]
    start = photo(0,blade,lens)
    guide = tool.fit(start)
    original = tool.angle.guide(start)
    a = original['degrees'] or 0.
    dist = guide['back_mm'] or 0.
    b = guide['degrees'] or 0.
    saved = {}
    modes = {}
    for k,(back,delta) in zip(MODES,[(0,0),(0,a),(0,max(0.,a)),(dist,0),(dist,b)],strict=True):
        physical = (float(back*scale),float(delta+scatter if delta else 0.))
        view = moved(lens,*physical)
        if physical not in saved:
            images = [photo(2+j,p,view) for j,p in enumerate(poses)]
            checks = [study.grade(t) for t in images]
            still = photo(1,blade,view)
            post = tool.fit(still)
            saved[physical] = (dict(back=physical[0],angle=physical[1],after=post,checks=checks,
                                     complete=all(t['both'] for t in checks),
                                     pair=all(wrist_ok) and all(t['both'] for t in checks)),images)
        modes[k] = saved[physical][0]
        if i<4 and k in ('original','fit'):
            for name,picture in zip(('empty','high'),(start if k=='original' else photo(1,blade,view),
                                                     saved[physical][1][1]),strict=True):
                if not cv2.imwrite(str(ROOT/f'{i}-{k}-{name}.png'),picture):
                    raise OSError(ROOT)
    return dict(seed=seed,guide=guide,wrist=wrist_ok,modes=modes)


def grade(rows):
    scores = {}
    for k in MODES:
        values = [r['modes'][k] for r in rows]
        results = {}
        for f in ('complete','pair'):
            results[f] = dict(n=sum(v[f] for v in values),
                              losses=[r['seed'] for r in rows if r['modes'][k][f] and not r['modes']['fit'][f]],
                              gains=[r['seed'] for r in rows if not r['modes'][k][f] and r['modes']['fit'][f]])
        sizes = [v['after']['radius_px'] for v in values if v['back'] and 'radius_px' in v['after']]
        scores[k] = dict(**results,back=sum(v['back']!=0 for v in values),aim=sum(v['angle']!=0 for v in values),
                         visible=sum(v['after']['degrees'] is not None for v in values),
                         size_error=float(np.mean(np.abs(np.array(sizes)-72))) if sizes else None,
                         resized=len(sizes))
    return scores


def main():
    cv2.setNumThreads(1)
    start = process_time()
    rows = [trial(i) for i in range(96)]
    summary = grade(rows)
    old = study.ROOT/'results.json'
    files = {Path(__file__),Path(tool.__file__),ROOT/'PROTOCOL.md',*ROOT.glob('*.png'),old,
             *map(Path,json.loads(old.read_text())['pins'])}
    passed = {k:all(summary['fit'][f]['n']>summary[k][f]['n'] and
                    (k not in ('original','angle') or not summary[k][f]['losses'])
                    for f in ('complete','pair')) for k in MODES[:-1]}
    result = dict(rows=rows,summary=summary,passed=passed,cpu=process_time()-start,
                  abstain=sum(r['guide']['degrees'] is None for r in rows),
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    for k,v in summary.items():
        print(k,v['complete']['n'],v['pair']['n'],v['complete']['losses'],v['back'],v['aim'],v['visible'],v['size_error'])
    print(result['abstain'],passed,result['cpu'])


if __name__=='__main__':
    main()
