"""CL1182. Is the public startup estimate saturating on larger attachments?"""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from statistics import mean
import subprocess
from time import process_time
import numpy as np

from . import stroke_view as prior
from .stroke_view import pinhole

ROOT = Path('artifacts/cl1182_grip_range')
MAP = Path(__file__).with_name('motion_start.cjs')
PANELS = (1006,1029,1072,1148,1159,1164,1170,1175)
MODES = ('original','extended','broad','static')
STEP = 360/4096


def practice(poses,width,n=8192):
    """CL1003 conditional synthetic practice with adjustable pitch support."""
    rng = np.random.default_rng(1003)
    def noise(width):
        return rng.uniform(-width,width,n)
    eye = np.column_stack((.515+noise(.125),noise(.06),.164+noise(.035)))
    f = 535.+noise(65.)
    forward = pinhole.unit(np.column_stack((-np.ones(n),-eye[:,1]/eye[:,0]+noise(.065),-.11+noise(.065))))
    x = pinhole.unit(np.cross(forward,[0.,0.,1.]))
    y = np.cross(forward,x)
    roll = np.radians(noise(24.))[:,None]
    camera = np.stack([np.cos(roll)*x+np.sin(roll)*y,np.cos(roll)*y-np.sin(roll)*x,forward],axis=1)
    angle = noise(width)
    tilt = pinhole.rotation(np.radians(angle))
    offset = np.column_stack((noise(.002),noise(.016),noise(.006)))
    offset += (rng.random(n)<.7)[:,None]*.092*(tilt[:,:,1]-[0.,1.,0.])
    radius,h = .076+noise(.001),.006+noise(.0008)
    samples = []
    for j,pose in enumerate(poses):
        normal = pose[3:]/np.linalg.norm(pose[3:])
        axis = np.cross([0.,1.,0.],normal)
        axis /= np.linalg.norm(axis)
        body = np.column_stack((axis,np.cross(normal,axis),normal))
        base = pose[:3]-poses[0,:3]
        tip = tilt[:,:,2]@body.T
        center = base+offset@body.T+h[:,None]*tip
        if j:
            center += rng.normal(0.,[.00009,.00015,.00024],(n,3))
        image = pinhole.conic(pinhole.transform(camera,center-eye),pinhole.transform(camera,tip),f,radius)
        image += rng.normal(0.,[.105,.105,.11,.09,.13],(n,5))
        samples.append(image)
    return np.stack(samples,axis=1),angle


def poses(q):
    return np.array(json.loads(subprocess.check_output(['node',str(MAP)],input=json.dumps(q).encode())))


def predict(views,positions):
    if not views or len(views[0])<3:
        return dict.fromkeys(MODES,0.)
    sample = np.array([np.median(v,axis=0) if v else np.zeros(5) for v in views])[None]
    out = {}
    for width in (4.,8.):
        x,y = practice(positions,width)
        def estimate(ix):
            if any(len(views[j])<3 for j in ix):
                return 0.
            fit = pinhole.train(prior.design(x,ix),y)
            return float(pinhole.predict(fit,prior.design(sample,ix))[0])
        z = estimate((1,2))
        if width==4.:
            out.update(original=float(np.clip(z,-3,3)),extended=float(np.clip(z,-8,8)))
        else:
            out.update(broad=float(np.clip(z,-8,8)),static=float(np.clip(estimate(()),-8,8)))
    return out


def residual(angle,estimate):
    counts = max(-18,min(18,int(np.floor(-estimate/(3*STEP)+.5))))
    return abs(angle+3*STEP*counts)


def report(rows):
    if not rows:
        return dict(n=0)
    d = dict(n=len(rows))
    for k in MODES:
        err = [abs(r['angle']-r['estimate'][k]) for r in rows]
        d[k] = dict(mae=mean(err),worst=max(err),within=sum(e<=1 for e in err),
                    wrong=sum(r['angle']*r['estimate'][k]<=0 for r in rows),
                    residual=mean(residual(r['angle'],r['estimate'][k]) for r in rows))
    return d


def grade(rows):
    all_rows = report(rows)
    small = report([r for r in rows if abs(r['angle'])<=3])
    large = report([r for r in rows if abs(r['angle'])>3])
    panels = sorted({r['panel'] for r in rows})
    without = {p:report([r for r in rows if r['panel']!=p]) for p in panels}
    gains,passed = {},{}
    for k in ('extended','broad'):
        gains[k] = {b:min(d[b]['mae']-d[k]['mae'] for d in [all_rows,*without.values()])
                    for b in MODES if b!=k}
        passed[k] = (min(gains[k][b] for b in ('original','static'))>0
                     and large[k]['mae']<large['original']['mae']
                     and small[k]['mae']<=small['original']['mae']+.25)
    return dict(all=all_rows,small=small,large=large,without=without,gains=gains,passed=passed)


def main():
    start = process_time()
    rows,duplicates,seen = [],[],set()
    files = {Path(__file__),Path(prior.__file__),Path(pinhole.__file__),MAP,MAP.with_name('delayed_contacts.cjs'),
             ROOT/'PROTOCOL.md'}
    for panel in PANELS:
        root, = ROOT.parent.glob(f'cl{panel}_*')
        for g in range(4):
            p = root/f'part-{g}.json.gz'
            files.add(p)
            with gzip.open(p) as f:
                r = json.load(f)[0]
            x = r['x']
            assert not r['offer'] and x['views'] and x['q']
            key = sha256(json.dumps([x['views'],x['q']]).encode()).hexdigest()
            if key in seen:
                duplicates.append(r['seed'])
                continue
            seen.add(key)
            estimate = predict(x['views'],poses(x['q']))
            assert abs(estimate['original']-r['estimate'])<1.e-8,(r['seed'],estimate,r['estimate'])
            rows.append(dict(panel=panel,g=g,seed=r['seed'],angle=r['angle'],estimate=estimate,key=key))
    scores = grade(rows)
    d = dict(rows=rows,duplicates=duplicates,scores=scores,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files},
             cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(duplicates,d['cpu'])
    for k in ('all','small','large','gains','passed'):
        print(k,scores[k])


if __name__=='__main__':
    main()
