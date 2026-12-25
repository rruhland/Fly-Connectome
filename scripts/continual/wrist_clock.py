"""CL1035. A gripper-mounted camera sees the background move during calibration."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import subprocess
from time import process_time
from unittest.mock import patch

import numpy as np
from . import camera_phase as prior
from .camera_phase import fit,scene,score,load

ROOT = Path('artifacts/cl1035_wrist_clock')


class Flow:
    """Track corners of the first view, checking reverse registration."""
    def __init__(self):
        self.base = None
        self.points = None
        self.guess = None

    def add(self,image):
        import cv2
        gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        if self.base is None:
            self.base = gray
            self.points = cv2.goodFeaturesToTrack(gray[:gray.shape[0]//2],90,.03,15)
            if self.points is not None:
                self.guess = self.points.copy()
        if self.points is None:
            return
        opts = dict(maxLevel=2,winSize=(21,21),flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        p,ok,_ = cv2.calcOpticalFlowPyrLK(self.base,gray,self.points,self.guess,**opts)
        back,valid,_ = cv2.calcOpticalFlowPyrLK(gray,self.base,p,self.points.copy(),**opts)
        good = (ok&valid).astype(bool) & (np.linalg.norm(back-self.points,axis=2)<.7)
        delta = (p-self.points)[good]
        if len(delta)<10:
            return
        # Estimate common displacement at a fixed image location to avoid
        # substituting flow from a changing set of image rows.
        src = self.points[good]
        matrix,mask = cv2.estimateAffine2D(src,delta,ransacReprojThreshold=1.3)
        if matrix is None or mask.sum()<10:
            return
        self.guess = self.points+cv2.transform(self.points,matrix).astype(np.float32)
        return matrix@np.array([.5*gray.shape[1],.25*gray.shape[0],1.])


def estimate(q,frames,body=True):
    if len(frames)<20 or np.max(np.ptp(np.array(frames)[:,1:],axis=0))<3:
        return 50.
    angles = np.asarray(q)
    features = np.column_stack((angles[:,1:4].sum(axis=1),angles[:,0])) if body else angles
    return prior.infer(features,frames)


def capture(i):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    rng = np.random.default_rng(103500+i)
    commands,_ = fit.commands(json.loads((fit.ROOT/'results.json').read_text())['model']['axes'],'learned')
    args = dict(commands=commands.tolist(),stops=[],sign=(1,0,-1)[i%3],alternate=bool((i//2)%2))
    tape = json.loads(subprocess.check_output(['node',str(fit.earlier.SCRIPT)],input=json.dumps(args).encode()))['trace']
    q = (np.rint(np.array([t['measured'] for t in tape])/fit.STEP)*fit.STEP).tolist()
    seed,rig,sensor,angle,offset = scene.configuration(103500+i,'wide')
    flex = bool(i%2)
    u = rng.uniform
    rig = replace(rig,wrist_at=(u(-.015,.015),u(-.205,-.172),u(.032,.053)),
                  wrist_aim=(u(-.045,.045),1.,u(.40,.55)),wrist_f=u(225,280),
                  mount_gain=.18 if flex else 0.,pitch_gain=.4 if flex else 0.)
    world = scene.flexible_desk.World(rig,seed,'empty')
    world.times[0] = 0.
    for j,r in enumerate(tape):
        world.advance(j,r['steps'])
    depth = u(.6,1.8)
    wall = depth*np.array([[x,1,z] for x,z in [(-2,3),(2,3),(2,-.85),(-2,-.85)]])
    src = np.array([[0,0],[1199,0],[1199,899],[0,899]],np.float32)
    texture = scene.scene_vertical.texture(seed)
    original = scene.camera.paint
    rot = scene.unseen_mount.rotation(angle)
    def paint(image,camera,current,frame):
        mat = cv2.getPerspectiveTransform(src,camera.project(wall).astype(np.float32))
        cv2.warpPerspective(texture,mat,(camera.width,camera.height),dst=image,borderValue=(166,)*3)
        original(image,camera,current,replace(frame,base=frame.base+frame.rotation@offset,rotation=frame.rotation@rot))
    def frame(t):
        return replace(world.sample(t),ball=None,fingers=None)
    rows = []
    with patch.object(scene.camera,'paint',paint):
        for sign in (-1,1):
            age = 50+sign*u(7,20)
            shutter = u(.016,.041)
            stream = scene.camera.Stream(rig,replace(sensor,shutter=shutter,samples=3),True,seed)
            marks,tracker = [],Flow()
            stamp = .11+u(0,.032)
            while stamp<(len(q)-1)/30:
                stream.sensor = replace(stream.sensor,age=(age+u(-4,4))*.001)
                image = stream.image(stamp,frame)
                stream.index += 1
                xy = tracker.add(image)
                if xy is not None:
                    marks.append([stamp,*map(float,xy)])
                stamp += .048 if rng.random()<.12 else .032
            silent = [[v[0],0.,0.] for v in marks]
            rows.append(dict(delay=age,shutter=shutter,estimate=estimate(q,marks),joints=estimate(q,marks,False),
                             stationary=estimate(q,silent),frames=marks))
    return dict(seed=seed,flex=flex,q=q,rows=rows),process_time()-start


def grade(data):
    a = prior.grade(data)
    b = prior.grade([dict(r,rows=[dict(v,estimate=v['joints']) for v in r['rows']]) for r in data])
    s = a['overall']
    return dict(body=a,joints=b,absolute=s['ordered']>=7 and s['fitted']<min(7,s['fixed']) and
                max(a[k]['fitted'] for k in ('flex','rigid'))<9,relative=s['span_error']<4)


def main():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(prior.__file__),Path(scene.scene_vertical.__file__),
             Path(scene.camera.__file__)}
    old = load(prior.ROOT/'results.json',files)
    files.update(map(Path,old['pins']))
    with ProcessPoolExecutor(4) as pool:
        data,cpu = zip(*pool.map(capture,range(8)))
    result = dict(data=data,summary=grade(data),cpu=sum(cpu)+process_time()-begin,
                  pins={str(p):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['summary'],result['cpu'])


if __name__=='__main__':
    main()
