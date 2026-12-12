"""Retarget attained joint trajectories by learning the geometry of paid approaches."""
from pathlib import Path
from time import process_time
import sys

import numpy as np
from scipy.spatial import cKDTree

from . import tt1005_stroke_observations as T, tt395_optical_board as Camera
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path('artifacts/tt1006_stroke_transport')
PLAN = ROOT/'protocol.json'
SCALE = np.array([2.0, .045, .035, .78, .65, .95])
ROLES = ('nearest','phase','affine','geometry','transport','combined')
VIEW = T.H.U.H.view


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert _read(T.ROOT/'summary.json')['advance']
    files = [Path(__file__),T.PLAN,T.ROOT/'summary.json',T.TEST,T.TRAIN,T.FIXTURE,Camera.MAP,
             Path(Camera.__file__),Path(T.__file__)]
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}
    _write(PLAN,dict(pins=pins,roles=ROLES,scale=SCALE.tolist(),
        method='For every unusual TT969 approach make one joint feedback trajectory '
            'from the public +6 observation. Fit all transformations on paid, launch-disjoint '
            'TT1005 practice. Align the phase of entire swings. Regress how face angles '
            'change with flight using the TT395 camera calibration and near-contact joint '
            'samples. Transform donor position and time by that measured camera Jacobian. '
            'Compare nearest, time alignment, affine readout, geometric translation only, '
            'face plus translation, and affine fit after transport. No teacher, simulation, '
            'score, future input or action evaluation at inference. TT951 rehearsal only. '
            'Old score labels are known.',
        gate='A single readout needs >=4 net matched gains over the 30/53 native prior '
             'with <=3 spoiled successes to advance to live play. Otherwise check whether '
             'any family of trajectories covers the failures and report limitations.'))


def sample(array, t, n):
    z = np.maximum(0,np.minimum(t,n[:,None]-1))
    lo = np.floor(z).astype(int)
    hi = np.minimum(lo+1,n[:,None]-1)
    i = np.arange(len(n))[:,None]
    return array[i,lo]+(z-lo)[...,None]*(array[i,hi]-array[i,lo])


def optical_contact(mapper,rows,keys,n):
    """Look for a 25 mm ball-to-face range in the demonstrated camera samples."""
    k = np.arange(rows.shape[1])[None,:]
    inbound = (rows[:,:,4]<-.85)&(k<n[:,None])&(k>=T.CUT)
    q = rows[:,:,6:11]
    pose = mapper.predict(q.reshape(-1,5)).reshape(*q.shape[:2],6)
    face = np.sign(pose[:,:,4:5])*pose[:,:,3:]
    off = rows[:,:,:3]-pose[:,:,:3]
    normal = np.sum(off*face,axis=2)
    delta = (normal-.025)**2 + .09*np.sum(off**2,axis=2)
    # Penalize early accidental overlaps with the observed ball flight.
    delta += (.006*(k-T.CUT-keys[:,0:1]))**2
    tick = np.argmin(np.where(inbound,delta,np.inf),axis=1)
    i = np.arange(len(tick))
    return q[i,tick],face[i,tick],tick


def pose_derivative(mapper,q):
    offsets = np.concatenate((np.eye(5),-np.eye(5)))*.001
    cloud = q[:,None,:]+offsets
    p = mapper.predict(cloud.reshape(-1,5)).reshape(len(q),10,6)
    p[:,:,3:] *= np.sign(p[:,:,4:5])
    return ((p[:,:5]-p[:,5:])/.002).transpose(0,2,1)


def train_face(keys,faces):
    # Learn the two face components that can change independently.
    z = keys[:,1:]-np.mean(keys[:,1:],axis=0)
    z = z/np.std(z,axis=0)
    y = faces[:,[0,2]]-np.mean(faces[:,[0,2]],axis=0)
    coef = np.linalg.solve(z.T@z+np.eye(z.shape[1])*12,z.T@y)
    return coef/np.std(keys[:,1:],axis=0)[:,None]


class Atlas:
    def __init__(self,rows,n,gain):
        self.gain,self.n = gain,n
        self.drive = rows[:,:,-5:]
        self.key = np.stack([VIEW(x) for x in rows[:,T.CUT,:6]])
        self.tree = cKDTree(self.key/SCALE)
        mapper = Camera.BodyMap()
        q,face,self.tick = optical_contact(mapper,rows,self.key,n)
        self.coef = train_face(self.key,face)
        self.jac = pose_derivative(mapper,q)
        self.q,self.face = q,face

    def transport(self,idx,key,orient):
        """Retain the paid offset to the ball in a translated frame.

        A donor's axial paddle displacement dy changes intercept time by dy/vy.
        Fold that timing displacement into the two lateral constraints. The two
        angular constraints use only the normal slope learned from wins.
        """
        delta = key[1:]-self.key[idx,1:]
        j = self.jac[idx]
        tangent = j[:,[0,2]]-(key[[3,5]]/key[4])[None,:,None]*j[:,1:2]
        jac = np.concatenate((tangent,j[:,[3,5]]),axis=1)
        goal = np.column_stack((delta[:,:2],(delta@self.coef)*orient))
        w = np.array([.025,.025,.065,.065])
        jac = jac/w[None,:,None]
        # Second axis is usually at the lower rail during the stroke.
        prior = np.diag(np.array([.18,.02,.14,.20,.20])**-2)
        jt = jac.transpose(0,2,1)
        dq = np.linalg.solve(jt@jac+prior,jt@(goal/w)[:,:,None])[:,:,0]
        shift = np.sum(j[:,1]*dq,axis=1)*60/key[4]
        return dq,shift

    def sequences(self,x):
        key = VIEW(x)
        dist,idx = self.tree.query(key/SCALE,k=24)
        diff = self.key[idx]-key
        weight = np.exp(-.5*(dist**2-dist[0]**2))
        weight /= weight.sum()
        phi = np.column_stack((np.ones(len(dist)),diff/SCALE))
        lhs = phi.T*weight
        ridge = np.diag([0]+[.12]*6)
        coef = np.linalg.solve(lhs@phi+ridge,lhs)[0]
        def timed(lag):
            t = np.arange(T.N)+T.CUT+lag[:,None]
            return sample(self.drive[idx],t,self.n[idx])
        def blend(a,d):
            return np.einsum('i,ijk->jk',a,d)
        raw = timed(diff[:,0])
        out = [raw[0],blend(weight,raw),blend(coef,raw)]
        for orient in (False,True):
            dq,shift = self.transport(idx,key,orient)
            # Translating both q and its reference by dq leaves feedback on
            # velocity and reference error invariant. Only Kq changes the drive.
            moved = timed(diff[:,0]-shift)+(dq@self.gain[:,:5].T)[:,None,:]
            out.append(blend(weight,moved))
        out.append(blend(coef,moved))
        return np.stack(out)


def summarize(legal,paid):
    return dict(legal=legal.sum(0).tolist(),saved=legal[~paid].sum(0).tolist(),
                lost=(~legal[paid]).sum(0).tolist(),
                accessible=int(legal[~paid].any(1).sum()))


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    start = process_time()
    with np.load(T.TRAIN) as f:
        bank = Atlas(f['rows'],f['n'],f['gain'])
    with np.load(T.TEST) as f:
        drives = np.stack([bank.sequences(row[-1,:6]) for row in f['public']])
    assert drives.shape==(53,len(ROLES),32,5)
    prepared = process_time()-start
    print('prepared',prepared,'face slope',bank.coef,flush=True)
    y,paid = T.evaluate(drives)
    assert int((y[:,0]==paid).sum())==_read(T.ROOT/'summary.json')['agreement']
    stats = summarize(y[:,1:],paid)
    ok = [r for r,a,b in zip(ROLES,stats['saved'],stats['lost']) if a-b>=4 and b<=3]
    print(stats,ok,round(process_time()-start,2),flush=True)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,face=bank.coef.tolist(),
        paid=paid.tolist(),prior=y[:,0].tolist(),awards=y[:,1:].tolist(),stats=stats,
        advance=ok,prep=prepared,cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
