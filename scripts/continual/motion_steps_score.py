"""CL203. Score body prediction on movements withheld from practice."""
from pathlib import Path
from time import process_time
import numpy as np
from . import motion_steps as skill,center_capture as capture,signed_gap
from .center_capture import load,digest,_read,_write

ROOT = Path('artifacts/cl203_motion_steps')
STEPS = (1,4,8,12)


def references(b,u,limits):
    stride,lo,hi = limits[:,:5]
    r = np.broadcast_to(b['at_cue'][:,None,5:],u.shape[:2]+(5,))
    refs = []
    for j in range(u.shape[2]):
        goal = np.clip(r+u[:,:,j]*stride,lo,hi)
        r = np.where(b['lead'][:,None,None]>=14-j,goal,r)
        if j>=13:
            refs.append(r)
    np.testing.assert_allclose(refs[0][:,:9],np.repeat(b['state'][:,:,5:],3,axis=1),atol=1.e-10,rtol=0.)
    return np.stack(refs,axis=2)


def samples():
    from scripts.experimental import tt1065_rotary_transfer as body
    d,b,m,files = load()
    meta = capture.ROOT/'checks.json'
    assert all(digest(k)==h for k,h in _read(meta)['pins'].items())
    control = Path('artifacts/cl191_stroke_reuse/responses.npz')
    calib = signed_gap.optical.pass_check.stereo.ROOT/'results.json'
    shift = np.array(_read(calib)['observations'][0])
    arm = body.Arm()
    with np.load(capture.DATA) as z,np.load(control) as p:
        q,pose = z['q'],z['pose']
        ref = references(b,m['u'],p['limits'])
    np.testing.assert_array_equal(q[:,:9,0],np.repeat(b['state'][:,:,:5],3,axis=1))
    files.update([meta,capture.DATA,control,Path(__file__),ROOT/'PROTOCOL.md',body.MODEL,calib])
    files.update(Path(o.__file__) for o in (capture,body,skill))
    return d,b,q,pose,ref,arm,shift,files


def fit(d,b,q,ref):
    models = dict(fixed=None)
    ids, = np.where(d['panel']==0)
    wins = b['outcome'][ids,0,0]
    for name,ix in dict(one=ids[:1],eight=ids[:8],wins=ids[wins],faults=ids[~wins],
                        linear=ids,stock=ids,all=ids).items():
        model = models[name] = skill.Motion(linear=name=='linear')
        n = 12 if name=='all' else 1
        for i in ix:
            model.update(q[i,:n],ref[i,:n])
    return models


def summary(q,p,qhat,phat):
    valid = np.isfinite(q).all(1)
    gap = (phat[valid]-p[valid])
    angle = 2*np.arcsin(np.minimum(1.,np.linalg.norm(gap[:,3:],axis=1)/2))
    def stats(x):
        return np.percentile(x,[50,90]).tolist()
    return dict(n=int(valid.sum()),excluded=int((~valid).sum()),
                joints=np.mean(abs(q[valid]-qhat[valid]),axis=0).tolist(),angle=stats(angle),
                mm=stats(1000*np.linalg.norm(gap[:,:3],axis=1)))


def grade(model,q,p,r,arm,shift):
    flat = lambda x:x.reshape(-1,*x.shape[2:])
    x,y,z = map(flat,(q,p,r))
    pred = skill.rollout(model,x[:,5],x[:,6],z[:,5:19])
    poses = arm.pose(pred.reshape(-1,5)).reshape(*pred.shape[:2],6)
    poses[...,:3] += shift
    return {str(t):summary(x[:,6+t],y[:,6+t],pred[:,t-1],poses[:,t-1]) for t in STEPS}


def report():
    d,b,q,p,r,arm,shift,files = samples()
    start = process_time()
    models = fit(d,b,q,r)
    panels = []
    for g in range(2):
        ix = (d['panel']==1)&(b['group']==g)
        assert not set(d['launch'][ix])&set(d['launch'][d['panel']==0])
        parts = {}
        for key,sel in [('same',slice(0,1)),('other',slice(1,None))]:
            parts[key] = {k:grade(m,q[ix,sel],p[ix,sel],r[ix,sel],arm,shift) for k,m in models.items()}
        a = {k:v['8']['mm'][0] for k,v in parts['other'].items()}
        parts['passed'] = a['stock']<min(20.,a['one'],.75*a['linear'],.75*a['fixed'])
        panels.append(parts)
    return dict(panels=panels,advance=all(p['passed'] for p in panels),
                samples={k:m.samples for k,m in models.items() if m is not None},cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['advance'],r['samples'],r['cpu'])
    for p in r['panels']:
        for k,v in p['other'].items():
            print(k,[np.round(v[str(j)]['mm'],2).tolist() for j in STEPS],
                  np.round(v['8']['angle'],3),np.round(v['8']['joints'],3))
