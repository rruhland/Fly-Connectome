"""CL841. No setup, material or true camera fields enter either estimate."""
from hashlib import sha256
import json
from time import process_time
import numpy as np
from . import wrist_rebound as study

METHODS=('wrist','side','bank','both','joint')


def marks(obs):
    pairs=[(t,z) for t,z in obs if z is not None]
    if not pairs:
        return
    t,z=map(np.asarray,zip(*pairs))
    if sum(t<0)<4 or sum(t>=0)<12:
        return
    return t,z


def rms(values):
    return float(np.sqrt((values**2).sum()/len(values)))


def wrist(obs):
    seen=marks(obs)
    if seen is None:
        return dict(missing=True,positive=False)
    t,z=seen
    delta=z-np.median(z[t<0],axis=0)
    noise=rms(delta[t<0])
    moving=rms(delta[t>=0])
    return dict(missing=False,positive=moving>max(.2,3*noise),noise=noise,moving=moving,count=len(z))


def align(time,image,ticks,prediction):
    # Fit a static intercept and a constrained scale at each candidate age.
    def trial(age):
        x=np.interp(time-age,ticks,prediction)
        x-=x.mean()
        y=image-image.mean()
        scale=float(np.clip(x@y/max(1.e-10,x@x),.75,1.25))
        return dict(error=rms(y-scale*x),age=float(age),scale=scale)
    return min(map(trial,np.linspace(.020,.085,27)),key=lambda v:v['error'])


def side(obs,q,lever,bank):
    seen=marks(obs)
    if seen is None:
        return dict(missing=True,positive=False,learned=False)
    t,z=seen
    y=-z[:,1]*76./np.median(z[t<0,3])
    noise=rms(y[t<0]-np.mean(y[t<0]))
    origin=np.asarray(q)*study.motion.STEP@lever
    tick=np.arange(len(q))/30
    assert t[-1]-.02<=tick[-1]
    delta=np.diff(origin,prepend=origin[0])
    def fit(coef):
        return align(t,y,tick,origin+np.convolve(delta,coef)[:len(tick)])
    plain=fit([0.])
    axes=[fit(a) for a in bank]
    idx=int(np.argmin([r['error'] for r in axes]))
    margin=plain['error']**2-axes[idx]['error']**2
    return dict(missing=False,positive=plain['error']>max(.55,3*noise),learned=margin>=.10,
                best=idx,margin=margin,plain=plain,filters=axes,noise=noise,count=len(z))


def decide(w,s):
    return dict(wrist=w['positive'],side=s['positive'],bank=s['learned'],
                both=w['positive'] and s['positive'],joint=w['positive'] and s['learned'])


def score(rows):
    def tally(blade,mount,key):
        group=[r for r in rows if r['blade']==blade and r['mount']==mount]
        def stat(data):
            return dict(n=len(data),positive=sum(r['prediction'][key] for r in data),
                        missing=sum(r['side']['missing'] or r['wrist']['missing'] for r in data))
        return dict(all=stat(group),tilt=stat([r for r in group if not r['wait'] and r['angle']]),
                    level=stat([r for r in group if not r['wait'] and not r['angle']]),
                    waits=stat([r for r in group if r['wait']]))
    counts={key:{f'{b}{m}':tally(b,m,key) for b in (0,1) for m in (0,1)} for key in METHODS}
    passed={k:all(v[f'1{m}']['tilt']['positive']>=10 and v[f'0{m}']['all']['positive']<=1
                  for m in (0,1)) for k,v in counts.items()}
    return dict(counts=counts,passed=passed)


def report():
    data=study.panel.sim.play.read(study.ROOT/'frames.json.gz')
    for path,digest in data['hashes'].items():
        assert sha256(study.Path(path).read_bytes()).hexdigest()==digest
    bank=json.loads(study.BANK.read_text())
    rows=[]
    for r in data['rows']:
        for b in (0,1):
            s=side(r['obs'][f'side{b}'],r['q'],data['lever'],bank)
            for m in (0,1):
                w=wrist(r['obs'][f'wrist{b}{m}'])
                rows.append(dict(seed=r['seed'],blade=b,mount=m,wait=r['wait'],angle=r['angle'],
                                 adjustment=r['origin'][1],side=s,wrist=w,prediction=decide(w,s)))
    return dict(score(rows),rows=rows)


if __name__=='__main__':
    start=process_time()
    d=report()
    (study.ROOT/'results.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    for k,v in d['counts'].items():
        print(k,{a:[b[x]['positive'] for x in ('tilt','level','waits')] for a,b in v.items()})
    print(d['passed'],'CPU',process_time()-start)
