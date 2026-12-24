"""CL829. Empty side-view calibration from a stationary SO-101 body."""
from pathlib import Path
import numpy as np
from . import desk_cameras as optics, unseen_mount, scene_vertical, drift_views

ROOT=Path('artifacts/cl829_gripper_reference')
SOURCE=Path('scripts/experimental/tt19_so101_assets/so101_new_calib_camera.xml')
# CL701 Ready encoder readings and TT19 table mount relative to the gripper.
READY=np.array([11,-321,-316,637,-480])*2*np.pi/4096
GRASP=np.array([-.0079,-.000218121,-.085-.092])
BASE=np.array([[0.,-1,0],[1.,0,0],[0,0,1]])


class Body:
    def __init__(self):
        import mujoco as mj
        self.model=mj.MjModel.from_xml_path(str(SOURCE))
        self.data=mj.MjData(self.model)
        self.model.vis.quality.offsamples=0
        self.renderer=mj.Renderer(self.model,height=480,width=640)
        self.options=mj.MjvOption()
        self.options.geomgroup[:]=0
        self.options.geomgroup[2]=1
        self.options.sitegroup[:]=0
        self.renderer.enable_segmentation_rendering()
        self.colors=np.array([self.model.mat_rgba[k,:3] for k in self.model.geom_matid])
        self.dark=self.colors[:,0]<.5

    def close(self):
        self.renderer.close()

    def render(self,lens,jaw=-.1,shift=(0,0,0)):
        import mujoco as mj
        self.data.qpos[:]=np.r_[READY,jaw]
        mj.mj_forward(self.model,self.data)
        grip=self.data.body('gripper')
        origin=grip.xpos+grip.xmat.reshape(3,3)@GRASP
        self.renderer.update_scene(self.data,scene_option=self.options)
        for cam in self.renderer.scene.camera:
            cam.pos[:]=origin+BASE.T@(lens.eye+shift)
            cam.forward[:]=BASE.T@lens.axes[2]
            cam.up[:]=BASE.T@(-lens.axes[1])
            cam.orthographic=False
            cam.frustum_center=0.
            cam.frustum_near=.01
            cam.frustum_far=4.
            cam.frustum_top=.01*240/lens.focal
            cam.frustum_bottom=-cam.frustum_top
            cam.frustum_width=0.
        labels=self.renderer.render()
        return labels[:,:,0],labels[:,:,1]==int(mj.mjtObj.mjOBJ_GEOM)

    def image(self,lens,room,shade=210,jaw=-.1,shift=(0,0,0)):
        ids,visible=self.render(lens,jaw,shift)
        image=scene_vertical.wall(lens,room)
        image[visible]=np.where(self.dark[ids[visible],None],np.array([36,35,35]),shade)
        return image


def frames(rig,sensor,background,angle,seed,count=1):
    # Empty, stationary and held at Ready throughout each exposure. Place
    # the blade and handle on top of the background including the static arm.
    stream=optics.Stream(rig,sensor,False,seed)
    stream.background=background
    frame=optics.Frame(None,np.zeros(3),unseen_mount.rotation(angle))
    for j in range(count):
        yield stream.image(-1.9+.032*j,lambda _:frame)
        stream.index+=1


def extract(im):
    import cv2
    from .desk_marks import black_face
    from .visual_level import ellipse
    center,shape=black_face(im)
    if center is None:
        return None,None
    raw=ellipse(shape)
    if raw is None:
        return None,None
    radius=np.sqrt(np.linalg.eigvalsh(shape)[-1])
    v,u=np.where(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)<62)
    x,y=(u-center[0])/radius,(v-center[1])/radius
    # Exclude the blade and the distant background. Estimate an apparent
    # baseline to dark components in the visible wrist and camera housing.
    mask=(-2.95<x)&(x< -1.35)&(np.abs(y)<1.7)
    x,y=x[mask],y[mask]
    if len(x)<.045*radius**2:
        return raw,None
    dx,dy=x-x.mean(),y-y.mean()
    v=np.array([np.mean(x*y)/np.mean(x*x),np.mean(x),np.mean(y),np.mean(dx*dx),
                np.mean(dx*dy),np.mean(dy*dy),len(x)/radius**2,
                np.mean(dy**3),np.mean(dx*dy**2),np.mean(dx**2*dy)])
    return float(raw),v


def samples(images):
    marks=[extract(im) for im in images]
    slopes=[a for a,x in marks if a is not None]
    valid=[x for a,x in marks if x is not None]
    n=len(marks)//2+1
    return (float(np.median(slopes)) if len(slopes)>=n else None,
            np.median(valid,axis=0) if len(valid)>=n else None)


def fit(train):
    usable=[(x,a-target) for (a,x),target in train if x is not None]
    X,Y=map(np.array,zip(*usable))
    mu=X.mean(axis=0)
    scale=np.maximum(.0001,X.std(axis=0))
    X=(X-mu)/scale
    w=np.linalg.solve(X.T@X+np.eye(X.shape[1]),X.T@(Y-Y.mean()))/scale
    return dict(n=len(X),center=mu.tolist(),weights=w.tolist(),offset=float(Y.mean()))


def predict(model,observations):
    raw,x=observations
    if x is None:
        return 0.
    return float(raw-model['offset']-(x-model['center'])@model['weights'])


def random_view(seed,wide):
    from dataclasses import replace
    rng=np.random.default_rng(seed)
    a=rng.uniform
    extra=float(wide)
    roll=a(-13-2*extra,13+2*extra)
    class Camera(optics.Rig):
        def table(self):
            return drift_views.roll(super().table(),roll)
    depth=a(.46-.015*extra,.56+.015*extra)
    right=a(-.045-.01*extra,.045+.01*extra)
    height=a(.145-.01*extra,.186+.01*extra)
    rig=Camera(table_at=(depth,right,height),table_aim=(-1.,-right/depth+a(-.04,.04),-.11+a(-.04,.04)),
               table_f=a(505-15*extra,565+15*extra))
    sensor=replace(optics.Sensor(),gain=a(.82,.99),quality=int(a(75,93)))
    return rig,sensor,a(-4.,4.),a(176.,241.),a(-.13,.16)


def train(body):
    rows=[]
    for j in range(128):
        seed=829001+j
        rig,sensor,target,shade,jaw=random_view(seed,False)
        wall=body.image(rig.table(),100+j,shade,jaw)
        rows.append((samples(frames(rig,sensor,wall,target,seed)),target))
    return fit(rows)


def trial(model,body,rig,sensor,angle,room,seed,shade,jaw,shift=(0.,0.,0.),block=False):
    def see(bg):
        return samples(frames(rig,sensor,bg,angle,seed,5))
    nominal=body.image(rig.table(),room,shade,jaw,shift)
    empty=scene_vertical.wall(rig.table(),room)
    if block:
        nominal[:,:205]=empty[:,:205]
    a,x=observed=see(nominal)
    absent=see(empty)
    return dict(seed=seed,target=angle,visible=a is not None,used=x is not None,
                zero=0.,raw=a if a is not None else 0.,mean=a-model['offset'] if a is not None else 0.,
                absent=predict(model,absent),estimate=predict(model,observed),
                features=None if x is None else x.tolist(),shift=shift)


def grade(rows):
    def metrics(k):
        error=np.abs([r['target']-r[k] for r in rows])
        return dict(mae=float(error.mean()),within=int((error<=1.).sum()),worst=float(error.max()),
                    above_two=int((error>2.).sum()))
    scores={k:metrics(k) for k in ('estimate','zero','raw','mean','absent')}
    used=sum(r['used'] for r in rows)
    t=scores['estimate']
    return dict(n=len(rows),used=used,**scores,passed=(used>=.9*len(rows) and t['within']>=.75*len(rows)
                and t['mae']<1. and not t['above_two'] and
                all(t['mae']<scores[k]['mae'] for k in ('zero','raw','mean','absent'))))


def study():
    from . import drive_gain
    body=Body()
    try:
        model=train(body)
        rows=dict(nominal=[],shifted=[],new=[],blocked=[])
        for g in range(4):
            with scene_vertical.view(g,300+g):
                for key,level,angle,j in drive_gain.cases(g):
                    if level is None:
                        continue
                    rig,sensor=drive_gain.sim.motor.prior.rig_for(key['mode'],key['flex'])
                    args=(model,body,rig,sensor,angle,300+g,829201+3*g+j,212.,-.10)
                    rows['nominal'].append(trial(*args))
                    rows['blocked'].append(trial(*args,block=True))
                    for sign in (-1,1):
                        shift=(0.,sign*.015,sign*.006*(-1)**(j+g))
                        rows['shifted'].append(trial(*args,shift=shift))
        for j in range(24):
            seed=829301+j
            r,s,a,shade,jaw=random_view(seed,True)
            rows['new'].append(trial(model,body,r,s,a,500+j,seed,shade,jaw))
    finally:
        body.close()
    return dict(model=model,rows=rows,scores={k:grade(v) for k,v in rows.items()})


if __name__=='__main__':
    import cv2
    import json
    from time import process_time
    cv2.setNumThreads(1)
    start=process_time()
    result=study()
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('Training coverage',result['model']['n'])
    for k,d in result['scores'].items():
        print(k,d['used'],d['estimate'],d['zero']['mae'],d['absent']['mae'],d['passed'])
    print('CPU',process_time()-start)
