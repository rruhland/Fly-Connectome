"""CL068. Recall a single issued movement and its reward across paired images."""
from pathlib import Path
from time import process_time
import numpy as np
from . import first_view as old, paired_grip as job
from .paired_grip import ROOT,v,_read,_write,digest


def describe(mask):
    y,x = np.nonzero(mask)
    if len(x)<250 or min(x.min(),y.min())==0 or x.max()==383 or y.max()==287:
        return np.full(8,np.nan)
    f = v.cap.v.FOCAL
    rays = np.column_stack([x+.5-192.,y+.5-144.,np.full(len(x),f)])
    inv = 1/np.linalg.norm(rays,axis=1)
    w = f*inv**3
    rays *= inv[:,None]
    area = w.sum()
    w /= area
    center = w@rays
    center /= np.linalg.norm(center)
    plane = rays-(rays@center)[:,None]*center
    val,axes = np.linalg.eigh((plane.T*w)@plane)
    spread = np.sqrt(val[1:])
    a,b = (plane@axes[:,1:]/spread).T
    third = np.abs(w@np.column_stack([a**3,a*a*b,a*b*b,b**3]))
    return np.r_[np.log(area),np.log(spread),third,w@((a*a+b*b)**2)]


def metric(x):
    cov = np.atleast_2d(np.cov(x.T))
    return np.linalg.inv((15*cov+np.diag(cov.diagonal()))/16)


def distance(x,y,q,M):
    shift = y-x
    denom = ((shift@M)*shift).sum(-1)
    r = q[...,None,:]-x
    coeff = np.clip(((r@M)*shift).sum(-1)/np.maximum(1.e-12,denom),0.,1.)
    residual = r-coeff[...,None]*shift
    return ((residual@M)*residual).sum(-1)


def policy(x,y,q,action,win):
    m = metric(np.vstack((x,y)))
    d = distance(x,y,q,m)
    neighbors = np.argsort(d,axis=-1,kind='stable')[...,:30]
    chosen = action[neighbors][...,None]==np.arange(3)
    score = (1+(chosen*win[neighbors][...,None]).sum(-2))/(2+chosen.sum(-2))
    pooled = (1+np.bincount(action,weights=win,minlength=3))/(2+np.bincount(action,minlength=3))
    return np.where(np.isfinite(q).all(-1),score.argmax(-1),pooled.argmax()),d.argmin(-1)


def practice():
    v.load()
    win,_,_ = v.e.src.load()
    x,y = [],[]
    for i in range(3):
        with np.load(v.ROOT/f'images-{i}.npz') as f,np.load(ROOT/f'views-{i}.npz') as g:
            for group,masks in ((x,f['masks'][61:148,0]),(y,g['masks'])):
                group.extend(describe(m) for m in np.unpackbits(masks,axis=-1))
    x,y = np.stack(x),np.stack(y)
    assert x.shape==y.shape==(261,8) and np.isfinite([x,y]).all()
    history = v.prior(x[:,0].reshape(3,-1).T,win[61:148])
    np.testing.assert_array_equal(history[:,0],x[:,0])
    return x,y,history[:,1].astype(int),history[:,2]


def evaluate(rgb,practice_set):
    x,y,a,reward = practice_set
    q = np.stack([[describe(v.cap.red(im)) for im in row] for row in rgb])
    truth = np.broadcast_to(np.arange(3),q.shape[:2])
    def stats(move):
        return dict(correct=int((move==truth).sum()),first=int((move[0]==truth[0]).sum()),moves=move.tolist())
    full,index = policy(x,y,q,a,reward)
    pooled = (1+np.bincount(a,weights=reward))/(2+np.bincount(a))
    def template(data):
        return np.median(data.reshape(3,87,-1),axis=1)
    diagnostic = distance(template(x),template(y),q,metric(np.vstack((x,y)))).argmin(-1)
    return dict(full=stats(full),nearest=stats(index//87),template=stats(diagnostic),
                area=stats(policy(x[:,:1],y[:,:1],q[:,:,:1],a,reward)[0]),
                points=stats(policy(x,x,q,a,reward)[0]),pooled=stats(np.full(truth.shape,pooled.argmax())),
                valid=int(np.isfinite(q).all(-1).sum()))


def report():
    files = [ROOT/f'views-{i}.json' for i in range(4)]
    cpu = 0.
    for f in files:
        meta = _read(f)
        assert all(digest(k)==h for k,h in meta['pins'].items())
        cpu += meta['cpu']
    x,y,a,reward = data = practice()
    with np.load(old.DATA) as ref,np.load(ROOT/'views-3.npz') as new:
        base = evaluate(ref['rgb'],data)
        fresh = evaluate(new['rgb'],data)
    ok = (base['full']['first']==3 and base['full']['correct']>=13 and
          fresh['full']['correct']>=max(15,2+fresh['area']['correct'],2+fresh['points']['correct']))
    summary = np.median((y-x).reshape(3,87,-1),axis=1)
    files += [old.DATA,Path(__file__),Path(v.__file__),v.ROOT/'results.json',v.e.src.ROOT/'results.json']
    return dict(development=base,fresh=fresh,advance=ok,median_change=summary.tolist(),cpu=cpu,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    start = process_time()
    result = report()
    _write(ROOT/'results.json',result)
    print(result['advance'],result['cpu'],process_time()-start)
    print(result['development'],result['fresh'])
