"""CL831. An arm-only reference that discards absolute position in the wrist crop."""
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import gripper_reference as base, drive_gain as panel

ROOT=Path('artifacts/cl831_rigid_landmarks')


def features(image):
    import cv2
    from .desk_marks import black_face
    from .visual_level import ellipse
    center,shape=black_face(image)
    if center is None:
        return None,None
    radius=np.sqrt(np.linalg.eigvalsh(shape)[-1])
    # The face is only a crop and scale cue. Do not fit its bearing to the wrist.
    v,u=np.where(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)<62)
    dx,dy=(u-center[0])/radius,(v-center[1])/radius
    keep=(-3.35<dx)&(dx< -1.28)&(np.abs(dy)<1.75)
    mask=np.zeros(image.shape[:2],np.uint8)
    mask[v[keep],u[keep]]=1
    n,ids,stats,positions=cv2.connectedComponentsWithStats(mask)
    order=[k for k in range(1,n) if stats[k,4]>=.010*radius**2]
    order.sort(key=lambda k:-stats[k,4])
    if len(order)<2:
        return None,None
    # Top two dark components, indexed bottom to top to remove area order.
    # Relative centers describe a direction on the arm itself.
    i,j=sorted(order[:2],key=lambda k:-positions[k,1])
    p=(positions[i]-positions[j])/radius
    z=[*p,stats[i,4]/radius**2,stats[j,4]/radius**2]
    for labels in ([i],[j],order[:2],order):
        y,x=np.where(np.isin(ids,labels))
        x,y=(x-x.mean())/radius,(y-y.mean())/radius
        for d in (2,3,4):
            z.extend(float(np.mean(x**a*y**(d-a))) for a in range(d+1))
    return ellipse(shape),np.array(z)


def pivot(angle):
    # Hold the center fixed in the image reference frame. The offset to the
    # wrist then changes by this amount when the tool pivots about the grip.
    return (base.unseen_mount.rotation(angle)-np.eye(3))@np.array([0.,.092,0.])


def capture(body,rig,sensor,angle,room,seed,shade,jaw,shift,count,block=False):
    bg=body.image(rig.table(),room,shade,jaw,shift)
    if block:
        bg[:,:205]=base.scene_vertical.wall(rig.table(),room)[:,:205]
    frames=list(base.frames(rig,sensor,bg,angle,seed,count))
    pairs=[features(im) for im in frames]
    valid=[p for p in pairs if p[0] is not None]
    obs=(np.median([a for a,x in valid]),np.median([x for a,x in valid],axis=0)) if len(valid)>count//2 else (None,None)
    return obs,base.samples(frames)


def fit(body):
    data=[]
    for j in range(256):
        seed=831001+j
        rig,sensor,angle,shade,jaw=base.random_view(seed,False)
        rng=np.random.default_rng(seed+10000)
        shift=(0.,rng.uniform(-.018,.018),rng.uniform(-.009,.009))
        pair=capture(body,rig,sensor,angle,800+j,seed,shade,jaw,shift,1)
        data.append((pair,angle))
    return [base.fit([(p[k],a) for p,a in data]) for k in (0,1)]


def sample(body,models,rig,sensor,angle,room,seed,shade,jaw,shift,block=False):
    obs,ref=capture(body,rig,sensor,angle,room,seed,shade,jaw,shift,5,block)
    return dict(seed=seed,shift=list(shift),target=angle,used=obs[1] is not None,
                estimate=base.predict(models[0],obs),refit=base.predict(models[1],ref),
                original=base.predict(models[2],ref),zero=0.)


def grade(rows):
    n=len(rows)
    def metrics(k):
        error=np.abs([r[k]-r['target'] for r in rows])
        return dict(mae=float(error.mean()),within=int((error<=1.).sum()),
                    above_two=int((error>2.).sum()),worst=float(error.max()))
    scores={k:metrics(k) for k in ('estimate','refit','original','zero')}
    used=sum(r['used'] for r in rows)
    e=scores['estimate']
    return dict(n=n,used=used,**scores,passed=(used>=.9*n and e['within']>=.75*n and not e['above_two']
                and e['mae']<min(1.,scores['original']['mae'],scores['zero']['mae'])))


def study():
    body=base.Body()
    try:
        models=fit(body)+[json.loads((base.ROOT/'results.json').read_text())['model']]
        rows=dict(nominal=[],pivot=[],new=[],blocked=[])
        for g in range(4):
            with base.scene_vertical.view(g,300+g):
                for key,level,angle,j in panel.cases(g):
                    if level is None:
                        continue
                    r,s=panel.sim.motor.prior.rig_for(key['mode'],key['flex'])
                    args=(body,models,r,s,angle,300+g,829201+3*g+j,212.,-.10)
                    rows['nominal'].append(sample(*args,np.zeros(3)))
                    rows['pivot'].append(sample(*args,pivot(angle)))
                    rows['blocked'].append(sample(*args,pivot(angle),block=True))
        for j in range(32):
            seed=831501+j
            r,s,a,shade,jaw=base.random_view(seed,True)
            rng=np.random.default_rng(seed+10000)
            shift=pivot(a)+[0.,rng.uniform(-.015,.015),rng.uniform(-.006,.006)]
            rows['new'].append(sample(body,models,r,s,a,1200+j,seed,shade,jaw,shift))
    finally:
        body.close()
    return dict(models=models,rows=rows,scores={k:grade(v) for k,v in rows.items()})


if __name__=='__main__':
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    result=study()
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('Training coverage',[m['n'] for m in result['models']])
    for k,d in result['scores'].items():
        print(k,d['used'],d['estimate'],d['refit']['mae'],d['original']['mae'],d['passed'])
    print('CPU',process_time()-start)
