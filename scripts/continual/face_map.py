"""CL079. Predict pose at a borrowed depth with a learned optical body map."""
from pathlib import Path
import numpy as np
from . import wing_drive as w

ROOT = Path('artifacts/cl079_face_map')
PLAN = ROOT/'PROTOCOL.md'
DATA = ROOT/'returns.npz'
ROLES = ('original','nearest','full','position','normal','clock')


def features(keys,depth):
    x,z,time,vx,vy,vz = (keys*w.SCALE).T
    dt = (depth+1.53)/np.minimum(vy,-.5)
    plane = np.column_stack([x+vx*dt,z+vz*dt-4.905*dt**2])
    design = np.column_stack([keys,(depth+1.53)/.10,dt/.03])
    return plane,design


def outward(pose):
    return np.hstack([pose[:,:3],pose[:,3:]*np.sign(pose[:,4:5])])


def fit(keys,poses):
    plane,x = features(keys,poses[:,1])
    y = np.column_stack([poses[:,[0,2]]-plane,poses[:,3:]])
    center = x.mean(0)
    x = x-center
    coef = np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@y)
    return center,y.mean(0),coef


def predict(model,key,depth):
    center,bias,coef = model
    plane,x = features(key[None],np.array([depth]))
    y = bias+((x[0]-center)@coef)
    normal = y[2:]/max(1.e-8,np.linalg.norm(y[2:]))
    return np.r_[plane[0,0]+y[0],depth,plane[0,1]+y[1],normal]


def pose_error(targets,poses):
    offset = np.linalg.norm((targets-poses)[:,:3],axis=1)*1000
    angle = np.degrees(np.arccos(np.clip((targets[:,3:]*poses[:,3:]).sum(1),-1.,1.)))
    return np.c_[offset,angle]


def practice_errors(keys,poses,launch):
    predicted,nearest = [],[]
    for i,key in enumerate(keys):
        take = launch!=launch[i]
        d = np.linalg.norm(keys[take]-key,axis=1)
        p = poses[take][d.argmin()]
        nearest.append(p)
        predicted.append(predict(fit(keys[take],poses[take]),key,p[1]))
    return np.stack([pose_error(poses,np.stack(x)) for x in (nearest,predicted)],axis=1)


def projection(arm,q):
    pose = arm.pose(q)[0]
    jac = arm.tangent(q)
    jac[3:] *= .15*np.sign(pose[4])
    return np.linalg.solve(jac.T@jac+.04**2*np.eye(5),jac.T)*[1,1,1,.15,.15,.15]


def encode(arm,keys,strokes):
    poses = outward(arm.pose(strokes[:,:5]))
    maps = np.stack([projection(arm,q[:5]) for q in strokes])
    return dict(keys=keys,strokes=strokes,poses=poses,maps=maps,model=fit(keys,poses))


def actions(memory,forecast,center,limits):
    key = w.key(forecast)
    j = np.linalg.norm(memory['keys']-key,axis=1).argmin()
    current = memory['poses'][j]
    desired = predict(memory['model'],key,current[1])
    delta = desired-current
    shifts = np.vstack([np.zeros(6),delta,delta*[1,1,1,0,0,0],delta*[0,0,0,1,1,1],delta])
    v = np.tile(memory['strokes'][j],(len(shifts),1))
    v[:,:5] += np.clip(shifts@memory['maps'][j].T,-.32,.32)
    v[-1,10] = 0.
    v = w.reflect(v,forecast,center)
    v[:,:5] = np.clip(v[:,:5],limits[1,:5],limits[2,:5])
    v[:,10] = np.clip(v[:,10]+60*forecast[2],3.,32.)
    return v,j,desired


def motion(reference,limits,values):
    return np.vstack([w.transfer.t.motion(reference,limits,z[:5],z[10],z[5:10],np.zeros((1,5)))
                      for z in values])
