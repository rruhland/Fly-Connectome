"""CL1382. Learn distinct contributions from joint and common response."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np

from .motion_delay import changed,response,source

ROOT = Path('artifacts/cl1382_group_response')
MODEL = ROOT/'fit.json'
practice = source.practice
MODES = ('joint','group')


def feedback(r):
    a = np.array(r['response'])
    return a[:,:3].sum(1) if a.ndim==2 else a


def effective(w,a):
    """Convert the group feature into ten bias terms for this activation."""
    out = w[...,:44].copy()
    if w.shape[-1]==54:
        x = np.clip((np.mean(a)-.46)/.2,-1.5,1.5)
        out[...,:10] += x*w[...,44:]
    return out


def case(r,rng):
    item,p,prior,t,u,shoulder = practice.example(r,rng,'weak')
    shift = rng.uniform(-1.1,1.1) if rng.random()<.75 else 0.
    q = changed(p,shift)
    if rng.random()<.4:
        for j in [31,40,49]:
            q[j:j+8] = changed(p,shift+rng.uniform(-.45,.45))[j:j+8]
    # Assisted synthetic earlier estimate. Keep the original calibration residual.
    a = feedback(r)+(response(q)-response(p))*rng.uniform(.65,1.05)+rng.normal(0.,.037,3)
    return dict(item,response=a),q,prior,t,u,shoulder


def evaluate(test,w,cases):
    scores = np.zeros(len(w))
    counts = np.zeros((len(w),3),int)
    for sample in cases:
        y,n = practice.evaluate(test,effective(w,sample[0]['response']),[sample])
        scores += y
        counts += n
    return scores/len(cases),counts


def train(mode):
    t = process_time()
    rng = np.random.default_rng(138200)
    rows = practice.parent.prior.practice()
    center = np.r_[json.loads(practice.MODEL.read_text())['models']['weak']['w'],np.zeros(10)]
    best = center
    bank = [center]
    scale = np.r_[np.full(10,1.5),np.full(30,.95),1.2,1.,1.,1.1,np.full(10,1.25)]
    with source.fork.runtime() as test:
        for _ in range(38):
            samples = [case(rows[i],rng) for i in rng.choice(len(rows),32,replace=False)]
            w = center+scale*rng.normal(size=(80,len(center)))
            w[0],w[1] = best,center
            if mode=='joint':
                w[:,44:] = 0.
            y,_ = evaluate(test,w,samples)
            elite = w[np.argsort(-y,kind='stable')[:10]]
            best = elite[0]
            center = .25*center+.75*elite.mean(0)
            scale = np.maximum(.12,.45*scale+.55*elite.std(0))
            bank.extend([center,best])
        rng = np.random.default_rng(138201)
        y,n = evaluate(test,np.array(bank),[case(r,rng) for _ in range(5) for r in rows])
        j = int(y.argmax())
    return dict(w=bank[j].tolist(),score=float(y[j]),initial=n[0].tolist(),wins=n[j].tolist(),index=j,cpu=process_time()-t)


def main():
    start = process_time()
    src = ROOT.parent/'cl1381_motion_delay/results.json'
    files = {Path(__file__),src,ROOT/'PROTOCOL.md',practice.MODEL,*map(Path,json.loads(src.read_text())['pins'])}
    with ProcessPoolExecutor(2) as pool:
        models = dict(zip(MODES,pool.map(train,MODES),strict=True))
    assert models['joint']['initial']==models['group']['initial']
    d = dict(models=models,training=json.loads(practice.MODEL.read_text())['training'],
             cpu=process_time()-start+sum(m['cpu'] for m in models.values()),
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    MODEL.write_text(json.dumps(d,allow_nan=False)+'\n')
    for k,m in models.items():
        print(k,m['initial'],m['wins'],m['index'],m['cpu'])


if __name__=='__main__':
    main()
