"""CL531. Public command history to predicted face offset and direct rate adjustment."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from scipy.spatial import cKDTree
from . import rebound_authority as prior,recall_motor as motor
from .rebound_authority import cuts,worker,engine,digest

ROOT = Path('artifacts/cl531_face_center')
SOURCES = [Path('artifacts')/f for f in ('cl405_experience_attention/fixed/live-1.json.gz',
        'cl459_future_credit/neutral/live-1.json.gz','cl459_future_credit/opposite/live-0.json.gz')]
LAGS = np.array([0,1,2,4,7,11,16,22,30,38])
ROLES = ('rolling','center','reverse','reference','wide','reversal')


def features(x,k):
    rows = x[np.maximum(k[:,None]-LAGS,0)].transpose(0,2,1)
    return np.concatenate((rows,rows[:,:,:-1]-rows[:,:,1:],np.broadcast_to(
        k[:,None,None]/40,(*rows.shape[:2],1))),axis=2)


def examples(files):
    for path in SOURCES:
        files.add(path)
        d = worker._read(path)
        for g in d['games']:
            obs = [o for p in g['points'] for o in p['obs']]
            for r in g['requests']:
                t = r['tick']
                a = np.array([o[2:] for o in obs[t:t+47]])
                q,x = a[:,0,:5],a[:,1,:5]
                yield features(x,np.arange(1,len(x))),q[1:]-x[1:]


class Recall:
    def __init__(self,files):
        x,y = map(np.vstack,zip(*examples(files)))
        self.x,self.y = x.transpose(1,0,2),y.T
        self.trees = [cKDTree(z) for z in self.x]

    def read(self,x,k):
        ft = features(x,k)
        dist,ix = map(np.stack,zip(*(tree.query(row,k=40) for tree,row in zip(self.trees,ft.transpose(1,0,2)))))
        axes = np.arange(5)[:,None,None]
        dx = self.x[axes,ix]-ft.transpose(1,0,2)[:,:,None]
        design = np.concatenate((np.ones((*ix.shape,1)),dx),axis=3)
        z = dist**2
        w = np.exp(-2*z/(.0001+z.max(2,keepdims=True)))
        transpose = design.swapaxes(2,3)*w[:,:,None]
        c = np.linalg.solve(transpose@design+np.eye(21)*.00002,transpose@self.y[axes,ix,None])[...,0]
        q = x[k]+c[:,:,0].T
        # Local derivative holding the read weights and the neighbor set fixed.
        gain = c[:,:,1:11].copy()
        gain[:,:,0] += 1
        gain[:,:,:-1] += c[:,:,11:20]
        gain[:,:,1:] -= c[:,:,11:20]
        return q,gain.transpose(1,0,2)


class Face:
    def __init__(self,files):
        from scripts.experimental import tt1065_rotary_transfer as body
        files.update([body.MODEL,engine.forecast.optics.gap.DATA,motor.BANK,Path(body.__file__),
                      Path(__file__),Path(motor.__file__),Path(prior.__file__),Path(cuts.__file__)])
        self.arm = body.Arm()
        self.shift = engine.load_shift()
        self.memory = Recall(files)
        self.stride,self.lo,self.hi = motor.Motor(False).limits[:,:5]

    def geometry(self,ref,u,f):
        refs = [ref]
        for v in u:
            refs.append(np.clip(refs[-1]+self.stride*v,self.lo,self.hi))
        j = round(f[2]*60)
        k = np.arange(max(1,j-3),min(len(u),j+6)+1)
        q,gain = self.memory.read(np.array(refs),k)
        pose = self.arm.pose(q)
        delta = (k/60-f[2])[:,None]
        gap = [f[0],prior.cam.PLANE,f[1]]+delta*f[3:6]-delta**2*[0.,0.,4.905]-pose[:,:3]-self.shift
        axis = pose[:,3:]*np.sign(pose[:,4:5])
        depth = (gap*axis).sum(1)-.026
        i = next((j for j,v in enumerate(depth) if v<=0),len(k)-1)
        a = i-1 if i else 0
        w = np.clip(depth[a]/(depth[a]-depth[i]),0.,1.) if depth[a]!=depth[i] else 1.
        diff = (1-w)*gap[a]+w*gap[i]
        return diff,int(k[i]),q[max(0,i-1):i+1],gain[max(0,i-1):i+1]

    def revise(self,u,start,info,reference=False):
        gap,k,angles,gains = info
        if k<=start+1:
            return np.zeros_like(u)
        center = self.arm.pose(angles[-1])[0]
        axis = center[3:]*np.sign(center[4])
        target = gap-axis*(gap@axis)
        # Smooth distributed increments up to the crossing. Protect velocity there.
        t = np.arange(len(u))
        z = (t-start+.5)/(k-start)
        basis = np.stack([np.exp(-.5*((z-x)/s)**2) for x,s in ((.22,.20),(.62,.20),(.91,.10))],1)
        basis[(t<start)|(t>=k)] = 0
        basis /= basis.sum(0)
        cumulative = np.vstack([np.zeros(3),basis.cumsum(0)])
        jac = []
        for h,(q,g) in enumerate(zip(angles,gains)):
            tick = k-len(angles)+1+h
            if reference:
                g = np.broadcast_to(np.eye(10)[0],g.shape)
            slope = g@cumulative[np.maximum(0,tick-LAGS)]
            jac.append(np.hstack([self.arm.tangent(q)*z for z in slope.T]))
        v = jac[-1]
        speed = 60*(v-jac[0])
        design = np.vstack((v[:3]/.015,axis@v[:3]/.004,v[3:]/.035,axis@speed[:3]/.20,np.eye(15)/.16))
        rate = np.linalg.lstsq(design,np.r_[target/.015,np.zeros(20)],rcond=None)[0]
        return basis@rate.reshape(3,5)/self.stride

    def propose(self,train,p,t,r):
        u = cuts.command(train,p,t,r)
        f = np.array(r['choice']['f'])
        rev = r['revision']
        if rev['changed']:
            f += rev['weight']*rev['gain']*np.array(rev['delta'])
        ref = np.array(p['obs'][t][3][:5])
        info = self.geometry(ref,u,f)
        dist = np.linalg.norm(info[0])
        du = self.revise(u,4,info) if dist>.076 else np.zeros_like(u)
        direct = self.revise(u,4,info,True) if dist>.09 else np.zeros_like(u)
        primary = du if dist>.09 else np.zeros_like(u)
        j,b = prior.reversal(x[1] for x in p['obs'][t:t+len(u)])
        late = self.geometry(ref,u,b)
        delta = self.revise(u,j,late) if np.linalg.norm(late[0])>.09 else np.zeros_like(u)
        cmds = np.stack((u,u+primary,u-primary,u+direct,u+du,u+delta))
        return np.clip(cmds,-.8,.8),dict(distance=float(dist),updated=float(np.linalg.norm(late[0])),tick=j)


def run(slot):
    files = set()
    train = worker.training(files)
    model = Face(files)
    data = iter(cuts.cases(slot,files))
    def requests(*args):
        return next(data)
    def commands(player,h,case):
        _,p,t,_,r,_ = case
        return model.propose(train,p,t,r)[0]
    def save(path,d):
        assert next(data,None) is None
        for f in files:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        worker._write(path,d)
    with patch.multiple(engine,source=cuts,ROOT=ROOT,requests=requests,commands=commands,_write=save):
        engine.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
