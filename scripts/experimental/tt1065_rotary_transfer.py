"""Fit a rotation-equivariant body schema using only earlier table tennis optics."""
from pathlib import Path
import sys
import numpy as np
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1065_rotary_transfer')
PLAN = ROOT/'protocol.json'
MODEL = ROOT/'table_tennis.npz'
OPTICAL = Path('artifacts/tt395_relative_policy')
DYNAMICS = Path('artifacts/tt653_body_feedback/model.json')


def basis(q,pan=-1,bend=-1):
    p,s,e,w,r = np.atleast_2d(q)[:,:5].T
    p = pan*p
    i,j,k = np.eye(3)[:,None,:]*np.ones_like(p)[None,:,None]
    lateral = np.cos(p)[:,None]*i+np.sin(p)[:,None]*j
    radial = -np.sin(p)[:,None]*i+np.cos(p)[:,None]*j
    vectors = [i,j,k,lateral,radial]
    for angle in (s,s+e,s+e+w):
        c,u = np.cos(bend*angle)[:,None],np.sin(bend*angle)[:,None]
        distal = c*radial+u*k
        vertical = -u*radial+c*k
        vectors.extend([distal,vertical])
    c,u = np.cos(r)[:,None],np.sin(r)[:,None]
    vectors.extend([lateral*c+vertical*u,-lateral*u+vertical*c])
    return np.stack(vectors,axis=-1)


def fit(q,pose,sign):
    a = basis(q,*sign)
    point = np.linalg.lstsq(a.reshape(-1,13),pose[:,:3].ravel(),rcond=None)[0]
    normal = np.linalg.lstsq(a[:,:,-2:].reshape(-1,2),pose[:,3:].ravel(),rcond=None)[0]
    return np.column_stack([point,np.r_[np.zeros(11),normal/np.linalg.norm(normal)]])


class Arm:
    def __init__(self,model=MODEL):
        with np.load(model) as f:
            self.coef,self.sign,self.motion = f['coef'],f['sign'],f['motion']

    def pose(self,q):
        p = basis(q,*self.sign)@self.coef
        return np.column_stack([p[:,:,0],p[:,:,1]])

    def tangent(self,q):
        u = np.eye(5)*.0001
        p = self.pose(np.vstack((q[:5]+u,q[:5]-u)))
        return (p[:5]-p[5:]).T/.0002


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = sorted(OPTICAL.glob('optical-calibration-*.npz'))
    assert len(files)==8
    _write(PLAN,dict(optics=list(map(str,files)),held=[12724,5860],
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files+
              [Path(__file__),OPTICAL/'body-map.json',DYNAMICS]},
        method='A rotary chain with base pan, three coplanar joints '
        'and wrist roll. Learn lengths, offsets, angular convention and '
        'face alignment from the TT395 optical marker archive via least '
        'squares. Use the two TT395 validation games only for reporting '
        'before refit on all table tennis optics. Store the learned TT653 '
        'response to joint reference changes. No ball bouncing or '
        'environments outside table tennis used for training.'))


def run():
    p = _read(PLAN)
    assert all(_hash(Path(k))==h for k,h in p['pins'].items())
    groups = [[],[]]
    for name in p['optics']:
        with np.load(name) as f:
            i = int(Path(name).stem.split('-')[-1])
            groups[int(i in p['held'])].append(np.c_[f['q'],f['pose']])
    a,b = map(np.vstack,groups)
    def errors(data,sign,coef):
        y = basis(data[:,:6],*sign)@coef
        return np.linalg.norm(y[:,:,0]-data[:,6:9],axis=1), np.degrees(np.arccos(np.clip(
            (y[:,:,1]*data[:,9:]).sum(1),-1,1)))
    def score(s):
        d,r = errors(a,s,fit(a[:,:6],a[:,6:],s))
        return float(np.mean(d*1000+r))
    sign = min([(j,k) for j in (1,-1) for k in (1,-1)],key=score)
    d,r = errors(b,sign,fit(a[:,:6],a[:,6:],sign))
    data = np.vstack([a,b])
    np.savez(MODEL,coef=fit(data[:,:6],data[:,6:],sign),sign=sign,motion=_read(DYNAMICS)['w'])
    stats = dict(protocol=_hash(PLAN),data=_hash(MODEL),train=len(a),held=len(b),sign=sign,
        mm=np.percentile(d*1000,[50,95]).tolist(),deg=np.percentile(r,[50,95]).tolist())
    print(stats)
    _write(ROOT/'summary.json',stats)


if __name__=='__main__':
    globals()[sys.argv[1]]()
