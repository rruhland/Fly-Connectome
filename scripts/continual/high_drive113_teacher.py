"""CL2113. Offline contact conditions over post-bounce native practice paths."""
from pathlib import Path
import sys

import numpy as np

from . import high_drive113_cases as cases
from .high_drive113_cases import ROOT, TRAIN, checked, save, sample

OUT = ROOT/"geometry.json.gz"
SPEED = np.array([.050,.031,.036,.047,.050])
CAP = np.array([.055,.043,.048,.057,.058])
# Measured end of the earlier smooth exchange, CL1974.
TURN = np.array([7.5,13.,11.5,7.,5.])*.58+1.25
SCALE = np.array([.54,.56,.67,.74,.72,.04,.03,.03,.04,.04,5.,.14,.49,.37])


def dot(a,b):
    return np.sum(a*b,axis=1,keepdims=True)


def ball(paths,index,t):
    """Continuous native position on the recorded microstep grid, outside deployment."""
    x = np.clip(t.ravel()*8.-paths[index,0,0]*480.,0.,paths.shape[1]-1.01)
    i = x.astype(int)
    b = paths[index,i]
    return b+(x-i)[:,None]*(paths[index,i+1]-b)


def prepared(rows):
    paths = [np.asarray(r["path"]) for r in rows]
    horizon = max(map(len,paths))
    length = np.array([r["base"]["approach"][0]*60. for r in rows])
    padded = np.stack([np.pad(p,((0,horizon-len(p)),(0,0)),mode="edge") for p in paths])
    return padded, length


def solve(rows, body, shift, rates, steps=34):
    paths, length = prepared(rows)
    ref = np.array([r["ref"][:5] for r in rows])
    last = np.array([r["tape"][0] for r in rows])*(5.2/60.)
    lo,hi = np.array(rows[0]["limits"])[1:]
    # Four initializations bracket earlier and later locations with either blade face.
    side = np.sign(np.array([r["f"][0] for r in rows]))
    index = np.repeat(np.arange(len(rows)),4)
    reverse = np.tile([1.,-1.,1.,-1.],len(rows))
    t0 = length[index]-np.tile([10.5,10.5,6.5,6.5],len(rows))
    x0 = ball(paths,index,t0)
    angle = np.clip(np.arctan2(abs(x0[:,1]),x0[:,2]+1.432),.22,1.56)
    s = side[index]
    bend = np.arctan2(x0[:,3]-.82,np.hypot(x0[:,1],x0[:,2]+1.432)-.032)
    q1 = np.clip(1.33-2.*bend+1.41,-.41,1.01)
    q2 = np.full(len(index),-1.26)
    q3 = -1.41-q1-q2
    q4 = -.7367+s*(2.52-angle+np.where(reverse<0.,-np.pi,0.))
    nominal = np.column_stack([angle*s,q1,q2,q3,q4,-.018*s,-.012*s**2,
              -.01*s**2,-.014*s**2,-.003*s,t0,.50*s**2,-.14*s,.73*s**2])

    def residual(z, detailed=False):
        repeated = len(z)//len(nominal)
        def expand(x):
            return x if repeated==1 else np.repeat(x,repeated,axis=0)
        i = expand(index)
        b = expand(nominal)+z*SCALE
        q,v,t = b[:,:5],b[:,5:10],b[:,10:11]
        p = ball(paths,i,t)
        incoming = p[:,4:7]
        pose, nxt = np.split(body.pose(np.vstack((q,q+.01*v))),2)
        sign = expand(reverse)[:,None]
        n = pose[:,3:]*sign
        gap = p[:,1:4]-pose[:,:3]-shift
        depth = dot(gap,n)
        tangent = gap-depth*n
        radius = np.linalg.norm(tangent,axis=1,keepdims=True)
        vel = (nxt-pose)*6000.
        push = dot(vel[:,:3],n)-dot(gap,vel[:,3:])*sign
        out = .90*incoming+n*(1.84*push-1.77*dot(n,incoming))
        duration = np.maximum(.27,b[:,11:12])
        travel = -np.expm1(-.54*duration)/.54
        target = np.column_stack((b[:,12:14],.78+9.81*(duration-travel)/.54))
        desired = (target-p[:,1:4])/travel
        net = np.clip(-p[:,2:3]/np.maximum(.6,out[:,1:2]),0.,.86)
        clearance = p[:,3:4]+net*out[:,2:3]-9.81*(-np.log1p(-.54*net)/.54-net)/.54
        anchors = np.hstack([q-4.*v,q+2.*v])
        excess = anchors-np.clip(anchors,np.tile(lo+.01,2),np.tile(hi-.01,2))
        move = q-ref[i]-2.*last[i]-TURN*v
        budget = CAP*np.maximum(1.,t-TURN-2.)
        debt = np.maximum(0.,abs(move)-budget)
        lower = np.maximum(paths[i,0,0:1]*60.+2.,length[i,None]-16.)
        upper = length[i,None]-5.
        late = t-np.clip(t,lower,upper)
        target_error = np.maximum(abs(b[:,12:14]-[0.,.68])-[.56,.54],0.)
        err = np.column_stack(((depth-.022)/.0018,tangent/.045,np.maximum(radius-.059,0.)/.004,
                    (out-desired)/.106,excess/.004,late/.08,target_error/.035,
                    np.maximum(0.,abs(v)-SPEED)/.0012,np.minimum(0.,clearance-1.045)/.028,
                    np.minimum(0.,out[:,1:2]-3.)/.09,np.minimum(0.,n[:,1:2]-.69)/.015,
                    np.maximum(0.,b[:,11:12]-.68)/.045,.43*z,vel[:,3:]/4.2,
                    debt*(rates/.009)))
        if detailed:
            return np.column_stack([b,radius,depth,out,clearance,p[:,2],push,np.max(debt,axis=1),
                                   np.sum(err**2,axis=1)])
        return err

    z = np.zeros_like(nominal)
    eye = np.eye(len(SCALE))
    damping = np.full((len(z),1,1),2.)
    for _ in range(steps):
        e = residual(z)
        y = (z[:,None]+.0001*eye).reshape(-1,len(eye))
        j = (residual(y).reshape(len(z),len(eye),-1)-e[:,None])/.0001
        step = np.linalg.solve(j@j.transpose(0,2,1)+damping*eye,j@e[:,:,None])[:,:,0]
        trial = np.clip(z-step,-1.55,1.55)
        better = (residual(trial)**2).sum(1)<(e**2).sum(1)
        z[better] = trial[better]
        damping = np.clip(damping*np.where(better,.43,4.)[:,None,None],.001,1.e7)
    return residual(z,True).reshape(len(rows),4,-1)


def run():
    files = {Path(__file__),Path(cases.__file__)}
    rows = checked(TRAIN,files)["rows"]
    body,shift,_ = sample.high.load(files)
    answers = {}
    for k in (0,1):
        z = np.concatenate([solve(rows[i:i+16],body,shift,k) for i in range(0,len(rows),16)])
        answers[str(k)] = z.tolist()
        for r,options in zip(rows,z,strict=True):
            if r["fault"]:
                b = options[np.argmin(options[:,-1])]
                print(k,r["index"],np.round(b[[10,14,15,16,17,18,19,20,22,23]],3),flush=True)
    save(OUT,files,solutions=answers,keys=[r["index"] for r in rows])


if __name__=="__main__":
    sys.setrecursionlimit(8200)
    run()
