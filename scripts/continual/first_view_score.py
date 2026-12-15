"""Estimate the three table wrist action values from the first wrist image."""
from pathlib import Path
import numpy as np
from .first_view import v,DATA,ROOT,NAMES,_read,_write,digest


def aspect(mask):
    y,x = np.nonzero(mask)
    if len(x)<250 or min(x.min(),y.min())==0 or x.max()==383 or y.max()==287:
        return np.nan
    rays = np.column_stack([x+.5-192.,y+.5-144.,np.full(len(y),v.cap.v.FOCAL)])
    inv = 1/np.linalg.norm(rays,axis=1)
    rays *= inv[:,None]
    weights = inv**3
    center = weights@rays
    center /= np.linalg.norm(center)
    plane = rays-(rays@center)[:,None]*center
    _,minor,major = np.linalg.eigvalsh((plane.T*weights)@plane)
    return .5*np.log(minor/major) if minor>0 else np.nan


def features(masks):
    pair = v.measure(masks)
    shape = np.array([aspect(np.unpackbits(m,axis=-1)) for m in masks.reshape(-1,288,48)])
    return np.concatenate((pair,shape.reshape(*pair.shape[:-1],1)),axis=-1)


def practice():
    x,_ = v.load()
    y,_,_ = v.e.src.load()
    rows = []
    for j in range(3):
        with np.load(v.ROOT/f'images-{j}.npz') as f:
            rows.append(f['masks'][61:148,0])
    z = features(np.stack(rows,1))
    np.testing.assert_allclose(z[:,:,:2],x[61:148,:,0])
    assert np.isfinite(z).all()
    scale = np.array([1.,1.,z[:,:,0].std()/z[:,:,2].std()])
    return [v.prior(z[:,:,k]*scale[k],y[61:148]) for k in range(3)],scale,np.median(z,axis=0)


def decide(history,queries):
    values = np.stack([v.estimate(history,q) for q in queries.ravel()])
    return values.argmax(1).reshape(queries.shape)


def report():
    info = _read(ROOT/'capture.json')
    assert all(digest(k)==h for k,h in info['pins'].items())
    history,scale,centers = practice()
    with np.load(DATA) as f:
        rgb = f['rgb']
    assert rgb.shape==(5,3,288,384,3)
    masks = np.packbits([[v.cap.red(frame) for frame in group] for group in rgb],axis=-1)
    z = features(masks)
    truth = np.broadcast_to(np.arange(3),z.shape[:2])
    def metrics(a):
        return dict(correct=int((a==truth).sum()),nominal=int((a[0]==truth[0]).sum()),moves=a.tolist())
    roles = {'pooled':metrics(decide(history[0],np.full(truth.shape,np.nan)))}
    for k,name in enumerate(NAMES):
        vals = z[:,:,k]
        roles[name] = metrics(decide(history[k],vals*scale[k]))
        nearest = np.argmin(abs(vals[:,:,None]-centers[:,k]),axis=2)
        roles[name+'_labeled'] = metrics(np.where(np.isfinite(vals),nearest,-1))
    advance = next((k for k in ('area','aspect') if roles[k]['nominal']==3 and roles[k]['correct']>=13),None)
    files = [ROOT/'capture.json',Path(__file__),Path(v.__file__),v.ROOT/'results.json',v.e.src.ROOT/'results.json']
    return dict(roles=roles,advance=advance,valid=int(np.isfinite(z).all(-1).sum()),
                centers=centers.tolist(),queries=np.where(np.isfinite(z),z,None).tolist(),
                cpu=info['cpu'],scale=scale.tolist(),pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['advance'],r['valid'],r['cpu'],r['roles'])
    print(r['centers'],r['queries'][0])
