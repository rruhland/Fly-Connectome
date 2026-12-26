"""CL1198. One saved external view, before the first calibration movement."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import cv2
import numpy as np
from . import frame_space as tool,desk_cameras as optics,drift_views,unseen_mount,separation

ROOT = Path('artifacts/cl1198_frame_space')


def tilt(lens,angle):
    x,y,z = lens.axes
    c,s = np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
    return replace(lens,axes=np.stack((x,c*y+s*z,c*z-s*y)))


def applied(guide,role,error):
    degrees = {'original':0.,'fixed':5.,'guided':guide['degrees'] or 0.,
               'startup':guide['degrees'] or 0.}[role]
    return float(degrees+error if degrees else 0.)


def still(rig,sensor,index,pose):
    camera = optics.Stream(rig,sensor,False,index)
    return camera.image(0.,lambda _:pose)


def grade(image):
    item = tool.held_view.inspect([image])['latest']
    room = 'ball_px' in item and item['ball_px'][1]>=1.3*item['ball_px'][2]
    return dict(face='face_px' in item,ball='ball_px' in item,room=room,
                both=bool(room and item.get('edges')==[True,True]))


def example(i):
    seed = 1198000+i
    rng = np.random.default_rng(seed)
    u = rng.uniform
    d,y,z = u(.45,.59),u(-.05,.05),u(.14,.20)
    tilt0,roll = u(-8,12),u(-12,12)
    class Rig(optics.Rig):
        def table(self):
            return tilt(drift_views.roll(super().table(),roll),tilt0+self.delta)
    rig = Rig(table_at=(d,y,z),table_aim=(-1.,-y/d+u(-.035,.035),-.11),table_f=u(480,610))
    sensor = optics.Sensor(gain=u(.76,1.03),quality=int(u(73,96)),samples=1)
    blade = optics.Frame(None,np.zeros(3),unseen_mount.rotation(u(-6,6)))
    rig.delta = 0.
    before = still(rig,sensor,seed,blade)
    guide = tool.guide(before)
    error = u(-.55,.55)
    points = [np.r_[rng.uniform(-.014,.014,2),h] for h in (.230,.333)]
    conditions = {}
    for k in ('original','fixed','guided'):
        rig.delta = applied(guide,k,error)
        image = still(rig,sensor,seed+100,blade)
        picture = tool.guide(image)
        if i<4 and k=='guided':
            for tag,im in [('before',before),('after',image)]:
                path = ROOT/f'{i}-{tag}.png'
                if not cv2.imwrite(str(path),im):
                    raise OSError(path)
                assert tool.guide(cv2.imread(str(path)))==tool.guide(im)
        tests = [grade(still(rig,sensor,seed+200+j,replace(blade,ball=p,fingers=p))) for j,p in enumerate(points)]
        conditions[k] = dict(delta=rig.delta,after=picture,views=tests,complete=all(t['both'] for t in tests))
    return dict(seed=seed,guide=guide,conditions=conditions)


def main():
    cv2.setNumThreads(1)
    start = process_time()
    rows = [example(i) for i in range(64)]
    summary = {}
    for k in ('original','fixed','guided'):
        outcomes = [r['conditions'][k] for r in rows]
        views = [t for v in outcomes for t in v['views']]
        summary[k] = dict(complete=sum(v['complete'] for v in outcomes),
                          changed=sum(bool(v['delta']) for v in outcomes),
                          recovered=sum(r['conditions']['guided']['complete'] and not r['conditions'][k]['complete'] for r in rows),
                          lost=sum(not r['conditions']['guided']['complete'] and r['conditions'][k]['complete'] for r in rows),
                          **{f:sum(t[f] for t in views) for f in views[0]})
    files = {Path(__file__),ROOT/'PROTOCOL.md',*ROOT.glob('*.png'),
             *[Path(m.__file__) for m in (tool,tool.marks,tool.held_view,optics,drift_views,unseen_mount,separation)]}
    result = dict(rows=rows,summary=summary,cpu=process_time()-start,
                  abstain=sum(r['guide']['degrees'] is None for r in rows),
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['abstain'],summary,result['cpu'])


if __name__=='__main__':
    main()
