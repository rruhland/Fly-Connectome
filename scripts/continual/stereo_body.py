"""CL055. Recover relative mounting change from two views of a moving racket."""
from pathlib import Path
from time import process_time

import numpy as np
from scipy.ndimage import label
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from . import stereo_capture as cam, optical_gap as gap
from .live_score import _read,_write,digest

ROOT = cam.ROOT
ROLES = ('carry','first','frozen','latest','reset','none')


def dot(mask):
    """Centroid of the largest connected red region, rejecting clipped views."""
    groups,n = label(mask,structure=np.ones((3,3)))
    if not n:
        return None
    areas = np.bincount(groups.ravel())[1:]
    k = int(np.argmax(areas))
    if areas[k]<40:
        return None
    y,x = np.nonzero(groups==k+1)
    if min(x.min(),y.min(),mask.shape[0]-1-y.max(),mask.shape[1]-1-x.max())<2:
        return None
    return np.array([x.mean(),y.mean()])


def rays(red,optics):
    xy = np.full((len(red),2,2),np.nan)
    for i,pair in enumerate(red):
        for j,(image,view) in enumerate(zip(pair,cam.VIEWS,strict=True)):
            u = dot(np.unpackbits(image,axis=-1))
            if u is not None:
                c = optics[view]
                xy[i,j] = (u-c['center'])/c['focal']
    return xy


def project(p,mat):
    z = p@mat[:,:3].T+mat[:,3]
    return z[...,:2]/z[...,2:]


def calibrate(xyz,uv):
    """Public lens parameters already applied. Fit pose on earlier joint estimates."""
    valid = np.isfinite(uv).all(1)
    p,y = xyz[valid],uv[valid]
    assert len(p)>=20
    center = p.mean(0)
    z = np.c_[p-center,np.ones(len(p))]
    blocks = np.stack([np.c_[z,z*0,-z*y[:,0:1]],np.c_[z*0,z,-z*y[:,1:2]]])
    m = np.linalg.svd(blocks.reshape(-1,12),full_matrices=False)[2][-1].reshape(3,4)
    m *= np.sign(m[2,3])
    u,_,v = np.linalg.svd(m[:,:3])
    rot = u@np.diag([1.,1.,np.linalg.det(u@v)])@v
    # Re-estimate distance after imposing a rigid camera orientation.
    q = (p-center)@rot.T
    A = np.broadcast_to(np.eye(2),(len(p),2,2))
    trans = np.linalg.lstsq(np.dstack([A,-y]).reshape(-1,3),
                             (y*q[:,2:]-q[:,:2]).ravel(),rcond=None)[0]
    def decode(t):
        r = Rotation.from_rotvec(t[:3]).as_matrix()
        return np.c_[r,t[3:]-r@center]
    def err(t):
        return (project(p,decode(t))-y).ravel()
    result = least_squares(err,np.r_[Rotation.from_matrix(rot).as_rotvec(),trans],
                           loss='soft_l1',f_scale=.008,max_nfev=200)
    assert result.success
    mat = decode(result.x)
    assert (p@mat[2,:3]+mat[2,3]>0).all()
    return mat


def locate(pair,mats):
    if not np.isfinite(pair).all():
        return None
    a = (mats[:,:2,:]-pair[:,:,None]*mats[:,2:3,:]).reshape(4,4)
    point = np.linalg.lstsq(a[:,:3],-a[:,3],rcond=None)[0]
    for u,m in zip(pair,mats):
        if m[2,:3]@point+m[2,3]<=0 or np.linalg.norm(project(point,m)-u)>.012:
            return None
    return point


def register(index,observations):
    """Estimate before seeing each image. First-game freeze continues through game zero."""
    saved,updates,anchor = [],[],[]
    last_game = -1
    def estimate(rows):
        return np.median(rows,axis=0) if rows else np.zeros(3)
    for (i,j,t),delta in zip(index,observations,strict=True):
        if i!=last_game:
            assert i==last_game+1
            local = []
            last_game = i
        running = estimate(updates)
        saved.append([running,updates[0] if updates else np.zeros(3),
                      estimate(anchor) if i else running,
                      updates[-1] if updates else np.zeros(3),
                      estimate(local),np.zeros(3)])
        if delta is not None:
            updates.append(delta)
            local.append(delta)
            if i==0:
                anchor.append(delta)
    return np.array(saved)


def load(name):
    d = _read(ROOT/f'{name}.json')
    assert all(digest(k)==h for k,h in d['pins'].items())
    with np.load(ROOT/f'{name}.npz') as f:
        data = dict(f)
    assert data['index'][0].tolist()==[0,0,0]
    return d,data


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    arm = body.Arm()
    prior,train = load('prior')
    test,data = load('test')
    assert not {d['launch'] for d in prior['points']}&{d['launch'] for d in test['points']}
    assert prior['optics']==test['optics']
    pixels = rays(train['red'],prior['optics'])
    source = arm.pose(train['q'])[:,:3]
    mats = np.stack([calibrate(source,u) for u in pixels.transpose(1,0,2)])
    seen = rays(data['red'],test['optics'])
    est = arm.pose(data['q'])[:,:3]
    idx = data['index']
    visual = [locate(p,mats) for p in seen]
    obs = [None if v is None else v-x for v,x in zip(visual,est)]
    # Merge read-only queries for a stroke onset before images at the same tick.
    timeline = [(tuple(row),1,n) for n,row in enumerate(idx)]
    inputs = []
    for i,h in enumerate(_read(cam.rd.BASE/'fixed.json')['files']):
        f = cam.rd.BASE/f'fixed-{i:02}.json.gz'
        assert digest(f)==h
        for j,p in enumerate(_read(f)['points']):
            for k,w in enumerate(p['windows']):
                if k:
                    timeline.append(((i,j,w['t']),0,len(inputs)))
                    inputs.append((i,j,k,gap.samples(w,arm)))
    timeline.sort()
    estimates = register([key for key,_,_ in timeline],[obs[n] if kind else None for _,kind,n in timeline])
    frames = estimates[[bool(kind) for _,kind,n in timeline]]
    starts = estimates[[not kind for _,kind,n in timeline]]
    rows = []
    for (i,j,k,(ix,raw)),shifts in zip(inputs,starts,strict=True):
        result = {s:gap.measure(ix,raw,d) for s,d in zip(ROLES,shifts)}
        rows.append(dict(i=i,j=j,k=k,estimates=result))

    # Evaluator only below this line.
    truth = cam.rd.ROOT/'original.npz'
    assert digest(truth)==_read(cam.rd.ROOT/'original.json')['data']
    with np.load(truth) as f:
        records = dict(f)
    poses = np.array([records[f'{i}_{j}'][t,3:6] for i,j,t in idx])
    np.testing.assert_allclose(data['q'][:,:5],[records[f'{i}_{j}'][t,9:14] for i,j,t in idx],atol=1e-10)
    dist = 1000*np.linalg.norm(est[:,None]+frames-poses[:,None],axis=-1)
    later = idx[:,0]>0
    # Report all later captures and the subset moving over 5 mm since the previous image.
    changed = later & (idx[:,2]>0) & (np.linalg.norm(poses-np.roll(poses,1,axis=0),axis=1)>.005)
    accuracy = {name:dict(n=int(np.sum(ids)),median=dict(zip(ROLES,np.median(dist[ids],axis=0).tolist())))
                for name,ids in [('later',later),('moving',changed)]}
    old = _read(gap.ROOT/'results.json')
    refs = _read(cam.rd.ROOT/'results.json')['review']
    for r,s,v in zip(rows,[d for d in old['records'] if d['k']],refs,strict=True):
        assert all(r[k]==s[k]==v[k] for k in ('i','j','k'))
        r['estimates'].update(reward=s['estimates']['carry'],informed=s['estimates']['informed'])
    pairs = list(zip(rows,refs))
    misses = [(r,t) for r,t in pairs if not t['contact']]
    groups = dict(miss=misses,first=[p for p in misses if p[0]['i']<6],
                  second=[p for p in misses if p[0]['i']>=6],contact=[p for p in pairs if p[1]['contact']])
    scores = {k:{s:gap.grade(group,s) for s in (*ROLES,'reward','informed')} for k,group in groups.items()}
    m = scores['miss']
    c = m['carry']
    useful = (c['seen']==c['n']==9 and c['euclidean']<=20 and c['euclidean']<m['none']['euclidean']
              and all(c['signs'][j][0]>=.8*c['signs'][j][1] for j in (0,2))
              and all(scores[k]['carry']['euclidean']<scores[k]['reward']['euclidean']
                      for k in ('first','second','miss')))
    continuing = (useful and all(c['euclidean']<=.9*m[k]['euclidean'] and
                  all(v['median']['carry']<=.9*v['median'][k] for v in accuracy.values())
                  for k in ('first','frozen','latest','reset')))
    files = [cam.PLAN,body.MODEL,ROOT/'test.json',ROOT/'prior.json',truth,cam.rd.ROOT/'results.json',
             gap.ROOT/'results.json',*[Path(f).resolve().relative_to(Path.cwd()) for f in
             (gap.__file__,__file__,body.__file__)]]
    return dict(useful=useful,continuing=continuing,matrices=mats.tolist(),accuracy=accuracy,
                prior=len(source),prior_read=np.isfinite(pixels).all(-1).sum(0).tolist(),
                captures=len(obs),accepted=sum(o is not None for o in obs),
                observations=[None if v is None else v.tolist() for v in obs],
                scores=scores,rows=rows,pins={str(f):digest(f) for f in files})


if __name__=='__main__':
    t = process_time()
    d = report()
    _write(ROOT/'results.json',d)
    print(process_time()-t,d['useful'],d['continuing'],d['prior'],d['prior_read'],d['accepted'],d['captures'])
    print(d['accuracy'])
    for k,v in d['scores'].items():
        print(k,{r:round(x['euclidean'],2) for r,x in v.items()},v['carry']['signs'])
