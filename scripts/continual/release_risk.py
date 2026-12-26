"""CL1524. Train against paired harm and variation in release and apparatus."""
import json
from pathlib import Path
import numpy as np
from . import response_preload as fit, response_preload_feedback as active
from .response_preload import old,src

ROOT = Path('artifacts/cl1524_release_risk')
MODEL = ROOT/'fit.json'
SPIN = (0.,-3.,3.)


def rewards(x):
    a,b,c,accel,travel,h,k,_,d,e,_ = x.transpose(2,0,1)
    margin = 1.5*np.clip((h-.045)/.030,-1.,1.)-.75*(d/.076)**2
    later = np.clip((k-.045)/.030,-1.,1.)-.65*(e/.076)**2
    return 3*a+3.5*b+c+.38*margin+.5*a*later-.025*accel-.001*travel


def loss_guard(records,groups):
    """Utility changes within the same launch, relative to candidate zero."""
    by_stress = []
    for x in records:
        value = rewards(x)
        losses = (np.maximum(0,x[:,0:1,:3]-x[:,:,:3])@[2.,1.5,.75])
        utility = value-value[:,0:1]-losses
        by_stress.append(np.stack([utility[groups==g].mean(0) for g in range(4)]))
    a = np.stack(by_stress)
    return .5*a.mean((0,1))+.25*a.mean(0).min(0)+.25*a.min(0).mean(0)


def variations(data):
    for spin in SPIN:
        panel = []
        for label,r,steps in data:
            p = list(r['params'])
            p[-4] += spin
            panel.append((label,dict(r,params=p),steps))
        yield panel


def score(panels,test,w,variant=None):
    return np.stack([fit.grade(group,test,w,variant)[1] for group in panels])


def learn(data,test):
    panels = list(variations(data))
    groups = np.array([r['group'] for _,r,_ in data])
    rng = np.random.default_rng(1524)
    center = best = np.zeros(fit.WIDTH)
    scale = np.full_like(center,1.6)
    history = []
    for i in range(32):
        w = center+scale*rng.normal(size=(72,fit.WIDTH))
        w[0],w[1],w[2] = 0.,best,center
        results = score(panels,test,w)
        benefit = loss_guard(results,groups)
        idx = np.argsort(-benefit,kind='stable')[:10]
        best = w[idx[0]].copy()
        history.append(float(benefit[idx[0]]))
        elite = w[idx]
        center = .25*center+.75*elite.mean(0)
        scale = np.maximum(.20,.45*scale+.55*elite.std(0))
        if i%4==0:
            print(i,history[-1],results[0,:,idx[0],:3].sum(0),old.job.cpu(),flush=True)
    return best,history


def screen(files):
    import gzip
    base = json.loads(old.BASE.read_text())
    follow = json.loads(old.FOLLOW.read_text())['w']
    rows = json.loads(active.PREFIX.read_text())['rows']
    for g in range(4):
        path = active.job.path(g,'base')
        files.append(path)
        archive = json.loads(gzip.decompress(path.read_bytes()))[:-1]
        table = archive[0]['local_body']
        for r,z in zip(rows[6*g:6*g+6],archive,strict=True):
            assert r['seed']==z['seed']
            body = z['local_body']
            steps = []
            for t in z['trace'][16+r['start']:16+r['stop']]:
                h = t['choice']['originalH']
                x = [fit.features(h,v) for v in (body,table,[body[1],body[0],body[2]])]
                steps.append((old.prepare(t,body,base,follow),np.array(x)))
            yield 'CL1519',r,steps


def summarize(rows,y):
    groups = np.array([r['group'] for _,r,_ in rows])
    total = y[:,:,:,:3].sum(-1)
    def summary(mask):
        a = total[:,mask]
        starts = (a>0)
        return dict(hits=a.sum(1).astype(int).tolist(),pairs=(a>=2).sum(1).tolist(),
                    opened=starts.sum(1).tolist(),lost=(starts[:,:,:1]&~starts).sum(1).tolist(),
                    accel=y[:,:,:,3][:,mask].mean(1).tolist())
    return dict(all=summary(groups>=0),groups=[summary(groups==g) for g in range(4)],
                utility=loss_guard(y,groups).tolist(),details=y.tolist(),
                keys=[[p,r['seed']] for p,r,_ in rows])


def main():
    files = [Path(__file__),Path(old.__file__),Path(fit.__file__),Path(active.__file__),
             Path(old.fork.__file__),old.fork.sim.CPP,old.fork.CONTACT,ROOT/'PROTOCOL.md',
             fit.MODEL,old.BASE,old.FOLLOW,src.PREFIX,active.PREFIX]
    train = list(fit.cases(files))
    with old.fork.runtime() as test:
        best,history = learn(train,test)
        prior = np.array(json.loads(fit.MODEL.read_text())['w'])
        w = np.stack([best*0,prior,best,best,best])
        doc = {}
        for mode,rows in [('practice',train),('screen',list(screen(files)))]:
            y = score(list(variations(rows)),test,w,[0,0,0,1,2])
            for case in rows:
                np.testing.assert_array_equal(fit.issue(case,w[:1],None)[0],case[1]['commands'][0])
            doc[mode] = summarize(rows,y)
            print(mode,doc[mode]['all'],flush=True)
        assert doc['screen']['all']['hits'][0][:2]==[26,25]
        assert doc['practice']['all']['hits'][0][:2]==[28,34]
    with MODEL.open('x') as f:
        json.dump(dict(w=best.tolist(),roles=['base','prior','risk','constant','swap'],spin=SPIN,
                  history=history,cpu=old.job.cpu(),pins=src.pins(files),**doc),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
