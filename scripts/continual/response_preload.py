"""CL1518. Learn an early response-conditioned joint adjustment in assisted practice."""
import gzip
import json
from pathlib import Path
import numpy as np
from . import flight_balance as old, paired_lift_prefix as src

ROOT = Path('artifacts/cl1518_early_drive')
MODEL = ROOT/'fit.json'
CENTERS = np.arange(8,-8,-2)
WIDTH = 2*len(CENTERS)
LABELS = ('base','learned','constant','swap')


def features(h,body):
    z = np.clip((np.array(body)-.45)/.32,-1.5,1.5)
    b = np.exp(-.5*((h-CENTERS)/1.65)**2)
    return np.vstack([np.outer(b,np.ones(3)),np.outer(b,z)])


def change(spec,u,v,bias):
    raw = np.clip(u+old.advance(spec,u,v,0.),-34,34)-u
    lim = spec[-1]
    return np.clip(np.floor(raw+np.clip(bias,-5.,5.)+.5),np.maximum(-8,v-lim),np.minimum(8,v+lim))


def cases(files):
    base = json.loads(old.BASE.read_text())
    follow = json.loads(old.FOLLOW.read_text())['w']
    panels = json.loads(src.PREFIX.read_text())['panels']
    for label,name in [('CL1508','cl1508_release_learning'),('CL1502','cl1502_release_learning')]:
        archive = {}
        for g in range(4):
            path = ROOT.parent/name/f'online-{g}.json.gz'
            files.append(path)
            rows = json.loads(gzip.decompress(path.read_bytes()))
            archive.update({r['seed']:r for r in rows[:-1]})
        table = archive[min(archive)]['local_body']
        for r in panels[label]['rows']:
            rec = archive[r['seed']]
            body = rec['local_body']
            assert (r['offer']!=0 or table==body)
            trace = rec['trace'][16+r['start']:16+r['stop']]
            steps = []
            for t in trace:
                h = t['choice']['originalH']
                steps.append((old.prepare(t,body,base,follow),np.array([features(h,v) for v in
                               (body,table,[body[1],body[0],body[2]])])))
            yield label,r,steps


def issue(case,weights,variant):
    _,r,steps = case
    start,stop = r['start'],r['stop']
    oldcmd = np.asarray(r['commands'][0])
    out = np.broadcast_to(oldcmd,(len(weights),*oldcmd.shape)).astype(float,copy=True)
    o = np.asarray(r['params'][111:114])
    u = v = np.zeros((len(weights),3))
    hi,lo = np.minimum(34,34-o),np.maximum(-34,-34-o)
    for j,(spec,x) in enumerate(steps,start):
        bias = weights@x[0] if variant is None else (weights[:,None,:]@x[variant])[:,0,:]
        delta = change(spec,u,v,bias)
        y = np.clip(u+delta,lo,hi)
        out[:,j,1:4] = y+o
        v,u = y-u,y
    out[:,stop:,1:4] = (u+o)[:,None,:]
    return out


def grade(data,test,weights,variant=None):
    details,rewards = [],[]
    for case in data:
        r = case[1]
        u = issue(case,weights,variant)
        hits = test(r['params'],u)
        v,h,d,t,_ = hits[:,1:4].transpose(2,0,1)
        win = np.cumprod((v>.05)&(h>=.045),axis=1)
        rates = np.diff(u[:,r['start']-1:r['stop'],1:4],axis=1)
        accel = (np.diff(rates,axis=1)**2).mean((1,2))
        travel = abs(rates).sum((1,2))
        margin = (t>0)*(.38+.70*np.clip((h-.045)/.028,-1,1.5)+.34*np.clip(v/.20,-1,1)-.6*(d/.076)**2)
        z = win@[2.8,3.4,1.8]+margin[:,0]+win[:,0]*margin[:,1]+.6*win[:,1]*margin[:,2]
        rewards.append(z-.03*accel-.001*travel)
        details.append(np.column_stack([win,accel,travel,h,d]))
    return np.mean(rewards,axis=0),np.stack(details)


def main():
    files = [Path(__file__),ROOT/'PROTOCOL.md',src.PREFIX,old.BASE,old.FOLLOW,Path(old.__file__),
             Path(src.__file__),Path(old.fork.__file__),old.fork.CONTACT,old.fork.sim.CPP]
    data = list(cases(files))
    assert len(data)==32
    rng = np.random.default_rng(1518)
    center = best = np.zeros(WIDTH)
    scale = np.ones(WIDTH)*2.
    history = []
    with old.fork.runtime() as test:
        for case in data:
            r = case[1]
            np.testing.assert_array_equal(issue(case,center[None],None)[0],r['commands'][0],
                                          err_msg=str(r['seed']))
        proof = old.fork.verify(test,[x[1] for x in data])
        for i in range(40):
            w = center+scale*rng.normal(size=(80,WIDTH))
            w[0],w[1] = best,center
            score,result = grade(data,test,w)
            idx = np.argsort(-score,kind='stable')[:12]
            best = w[idx[0]].copy()
            elite = w[idx]
            center = .25*center+.75*elite.mean(0)
            scale = np.maximum(.18,.45*scale+.55*elite.std(0))
            history.append(float(score.max()))
            if i%5==0:
                print(i,history[-1],result[:,idx[0],:3].sum(0),old.job.cpu(),flush=True)
        s,y = grade(data,test,np.stack([best*0,best,best,best]),[0,0,1,2])
    stats = old.summarize(y)
    n = np.array(stats['counts'])
    cost = np.array(stats['cost'])
    stats['advance'] = bool(n[1,1]>n[0,1] and n[1].sum()>=n[0].sum() and stats['loss']<=1
                            and cost[1,0]<=cost[0,0]*1.1)
    print(stats)
    with MODEL.open('x') as f:
        json.dump(dict(roles=LABELS,w=best.tolist(),proof=proof,summary=stats,values=s.tolist(),
                  history=history,keys=[[p,r['seed']] for p,r,_ in data],details=y.tolist(),
                  pins=src.pins(files),cpu=old.job.cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
