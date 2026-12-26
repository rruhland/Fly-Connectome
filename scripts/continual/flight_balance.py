"""CL1515. Assisted offline practice with an optical history and direct joint readout."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import bounce_value, support_prefix as prefixes, sliding_impact as fork
from . import release_learning as job

ROOT = Path('artifacts/cl1515_flight_balance')
FIT = ROOT/'fit.json'
BASE = ROOT.parent/'cl1386_return_play/policy.json'
FOLLOW = ROOT.parent/'cl1398_gradual_drive/fit.json'
STEP = 360/4096
CENTERS = np.array([-2.,1.,4.,7.])
DIRECTION = np.array([[1,1,1],[1,0,-1]])
WIDTH = 32
ROLES = ('base','learned','frozen','opposite','blind','common')


def remember(prior,arc):
    if arc is None:
        return prior
    z = float(arc['rise_mm'])
    if not np.isfinite(z):
        raise ValueError('Finite rise required')
    return float(np.clip((z-80.)/40.,-1.5,1.5))


def basis(h,ratio,lateral,prior):
    phase = np.exp(-.5*((h+CENTERS)/1.7)**2)
    context = np.array([1.,np.clip((ratio-.70)/.15,-1.5,1.5),np.clip(lateral/.25,-1.5,1.5),prior])
    return phase[:,None]*context


def prepare(trace,body,base,follow):
    c,o = trace['choice'],trace['opening']
    later = trace.get('renewed')
    h = later['h'] if later else c['h']
    w = follow if later or c['period'] is not None else base['motor']['one']
    r = np.asarray(w)
    a = np.clip((c['ratio']-.61)/.09,-2,2)
    f = (o['rise']/o['ratio']-2.1)/.35
    b = np.exp(-.5*((np.arange(-9,10,2)-h)/1.75)**2)
    first,ratio,fall,gain = r[:40].reshape((4,10))@b
    direct = first+a*ratio+np.clip(f,-2,2)*fall+np.clip((np.array(body)-.45)/.32,-1.5,1.5)*gain
    gains = np.asarray(base['transition'])
    z = gains[:4]@[1,h,a,f]
    blend = float(1/(1+np.exp(-np.clip(z,-35,35))))
    return direct,r[40:43],gains[5:],blend,h>=-10,4 if later or c['period'] is not None else 7


def advance(spec,u,v,bias):
    direct,w,g,blend,active,limit = spec
    avg = u.mean(1,keepdims=True)
    a = direct+w[0]*avg/18+w[1]*(u-avg)/12+w[2]*v/8
    def bound(x,d):
        return np.clip(np.floor(x+.5),np.maximum(-8,v-d),np.minimum(8,v+d))
    desired = bound(a,7) if active else 0.
    back = -g[0]*u+g[1]*v-g[2]*avg
    request = bound(blend*desired+(1-blend)*back,limit)
    return bound(request+np.clip(bias,-3,3),limit)


def examples(files):
    files.update([Path(__file__),ROOT/'PROTOCOL.md',BASE,FOLLOW,Path(fork.__file__),
                  Path(bounce_value.__file__),Path(prefixes.__file__),Path(job.__file__),
                  fork.CONTACT,fork.sim.CPP])
    base = json.loads(BASE.read_text())
    follow = json.loads(FOLLOW.read_text())['w']
    for g in range(4):
        for panel in prefixes.PANELS:
            ctx = prefixes.ROOT/f'{panel}_vision_{g}.json'
            archive = prefixes.SOURCE/panel/f'vision/local/part-{g}.json.gz'
            files.update([ctx,archive])
            rows = json.loads(ctx.read_text())['rows']
            live = json.loads(gzip.decompress(archive.read_bytes()))[:8]
            memory = 0.
            for r,z in zip(rows,live,strict=True):
                assert r['seed']==z['seed']
                trace = z['trace'][r['cut']:r['cut']+r['length']]
                start = r['update'][0] if r['update'] else len(trace)
                steps = []
                if start<len(trace):
                    t = trace[start]
                    assert t['effect']['n']==1 and t['effect']['request']
                    view = t['obs'].get('shaft') or {}
                    vy = view.get('vy') or 0.
                    ratio = t['choice']['ratio']
                    for frame in trace[start:]:
                        c = frame['choice']
                        steps.append((prepare(frame,r['response'],base,follow),
                                      basis(c['originalH'],ratio,vy,memory)))
                arc = bounce_value.read(z['detections'])[0]
                yield (r,panel,start,steps,memory,arc)
                memory = remember(memory,arc)


def apply(weights,case):
    r,panel,start,steps,prior,arc = case
    old = np.asarray(r['commands'][0])
    o = np.asarray(r['params'][111:114])
    out = np.broadcast_to(old,(len(weights),*old.shape)).astype(float,copy=True)
    if not steps:
        return out
    assert start>=2
    lo,hi = np.maximum(-34,-34-o),np.minimum(34,34-o)
    u = out[:,start-1,1:4]-o
    v = np.diff(out[:,start-2:start,1:4],axis=1)[:,0]
    w = weights.reshape(len(weights),2,16)
    for j,(spec,x) in enumerate(steps,start):
        bias = (w@x.ravel())@DIRECTION
        y = np.clip(u+advance(spec,u,v,bias),lo,hi)
        out[:,j,1:4] = y+o
        v,u = y-u,y
    out[:,r['length']:,1:4] = (u+o)[:,None,:]
    return out


def evaluate(w,cases,test):
    scores = []
    details = []
    for case in cases:
        r = case[0]
        a = apply(w,case)
        y = test(r['params'],a)
        v,h,d,t,_ = y[:,1:4].transpose(2,0,1)
        win = np.cumprod((v>.05)&(h>=.045),axis=1)
        rates = np.diff(a[:,r['lock']-1:r['length'],1:4],axis=1)
        accel = (np.diff(rates,axis=1)**2).mean((1,2))
        travel = abs(rates).sum((1,2))
        good = (t>0)*(.32+.7*np.clip(h/.065,0,1.3)+.22*np.clip(v/.18,0,1.)-.42*(d/.076)**2)
        reward = win@[2.3,2.5,1.8]+.7*good[:,0]+win[:,0]*good[:,1]+.7*win[:,1]*good[:,2]
        scores.append(reward-.029*accel-.001*travel)
        details.append(np.column_stack([win,accel,travel,h,d]))
    return np.mean(scores,axis=0),np.stack(details)


def controls(w):
    blind = w.reshape(2,4,4).copy()
    blind[:,:,2] = 0
    no = w.reshape(2,4,4).copy()
    no[:,:,3] = 0
    common = w.reshape(2,4,4).copy()
    common[1] = 0
    return np.stack([0*w,w,no.ravel(),2*no.ravel()-w,blind.ravel(),common.ravel()])


def train(trainset,test):
    rng = np.random.default_rng(1515)
    center = best = np.zeros(WIDTH)
    scale = np.ones(WIDTH)*1.4
    history = []
    for k in range(20):
        candidates = center+scale*rng.normal(size=(54,WIDTH))
        candidates[0],candidates[1] = best,center
        score,_ = evaluate(candidates,trainset,test)
        elite = candidates[np.argsort(-score,kind='stable')[:8]]
        best = elite[0].copy()
        center = .25*center+.75*elite.mean(0)
        scale = np.maximum(.15,.45*scale+.55*elite.std(0))
        history.append(float(score.max()))
        if k%5==0:
            print(k,history[-1],job.cpu(),flush=True)
    return best,history


def summarize(summary):
    win = summary[:,:,:3].sum(0).astype(int)
    a,b = summary[:,0,0],summary[:,1,0]
    mean = summary[:,:,3:5].mean(0)
    ok = (win[1,1]>=win[0,1]+2 and win[1].sum()>=win[0].sum()
          and (a>b).sum()<=1 and mean[1,0]<=mean[0,0]*1.1)
    return dict(counts=win.tolist(),cost=mean.tolist(),loss=int((a>b).sum()),advance=bool(ok))


def main():
    files = set()
    data = list(examples(files))
    fit,held = [[x for x in data if x[0]['group']%2==i] for i in range(2)]
    assert len(fit)==len(held)==32
    with fork.runtime() as test:
        for row in data:
            x = apply(np.zeros((1,WIDTH)),row)[0]
            np.testing.assert_array_equal(x,row[0]['commands'][0],err_msg=str(row[0]['seed']))
        proof = fork.verify(test,[d[0] for d in data])
        w,history = train(fit,test)
        results = {}
        for label,group in [('train',fit),('screen',held)]:
            values,summary = evaluate(controls(w),group,test)
            stats = summarize(summary)
            print(label,stats,flush=True)
            results[label] = dict(summary=stats,scores=values.tolist(),details=summary.tolist(),
                keys=[[r['seed'],p,q,a] for r,p,_,__,q,a in group])
    pins = {str(p.resolve().relative_to(Path.cwd())):job.digest(p) for p in files}
    doc = dict(w=w.tolist(),history=history,proof=proof,roles=ROLES,results=results,pins=pins,cpu=job.cpu())
    with FIT.open('x') as f:
        json.dump(doc,f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
