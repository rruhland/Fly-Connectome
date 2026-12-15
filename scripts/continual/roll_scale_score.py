"""CL071. Infer roll preference and a nuisance displacement from wrist appearance."""
from pathlib import Path
from time import process_time
import numpy as np
from . import roll_scale as sim
from .roll_scale import ROOT,rel,digest,_read,_write


def fit(x,y,a,awards):
    ids = rel.group(x[:,0])
    move = rel.STEP[rel.learn(ids,a,awards)['shared'].argmax(-1)]
    features = np.vstack([np.median(z[ids==i],axis=0) for z in (x,y) for i in range(3)])
    design = np.column_stack((np.ones(6),np.tile(move,2),np.repeat([-1,1],3)))
    assert np.linalg.matrix_rank(design)==3
    beta = np.linalg.lstsq(design,features,rcond=None)[0]
    metric = rel.p.metric(np.vstack((x,y)))
    transform = beta[1:]@metric
    return dict(x=x,y=y,metric=metric,action=move[ids],base=beta[0],
                readout=np.linalg.solve(transform@beta[1:].T,transform))


def predict(model,queries):
    valid = np.isfinite(queries).all(-1)
    inverse = (queries-model['base'])@model['readout'].T
    scaled = np.where(valid,np.rint(2*inverse[...,0]).clip(-3,3),0).astype(int)
    idx = rel.p.distance(model['x'],model['y'],queries,model['metric']).argmin(-1)
    nearest = np.where(valid,2*model['action'][idx],0)
    return scaled,nearest,inverse


def load():
    masks,win,stable,valid,info = [],[],[],[],[]
    for j,step in enumerate(sim.TWIST):
        path = ROOT/f'trials-{j}.json'
        d = _read(path)
        assert d['step']==step and all(digest(k)==h for k,h in d['pins'].items())
        info.append(d)
        with np.load(path.with_suffix('.npz')) as f:
            if not j:
                tapes,ids = f['u'],f['launch']
                assert tapes.shape==(96,7,32,5) and abs(tapes).max()<=.8
            np.testing.assert_array_equal(f['index'],np.arange(148,244))
            np.testing.assert_array_equal(f['u'],tapes)
            np.testing.assert_array_equal(f['launch'],ids)
            masks.append(f['mask'])
            win.append(f['win'])
            stable.append(f['stress'].all(-1))
            valid.append(f['valid'])
    win,stable,valid = map(np.stack,(win,stable,valid))
    assert not (stable&~win).any()
    return np.stack(masks),win,stable,valid,ids,info


def features(masks):
    return np.stack([[rel.p.describe(mask) for mask in np.unpackbits(group,axis=-1)] for group in masks])


def assess(sections):
    d = {}
    for panel,groups in sections.items():
        res = groups['novel']
        main = res['scaled']
        refs = [row for k,row in res.items() if k.startswith('fixed')]
        d[panel] = dict(accurate=main['matched']>=.75*main['n'],
                stable=main['stable']>max(row['stable'] for row in refs),
                legal=main['legal']>max(row['legal'] for row in refs),
                extra=main['stable']>=res['nearest']['stable']+2,
                retain=groups['neutral']['scaled']['lost']<=groups['neutral']['scaled']['added']+1)
    return d,all(all(g.values()) for g in d.values())


def report():
    masks,win,stable,valid,launch,info = load()
    z = features(masks)
    scaled,nearest,inverse = predict(fit(*rel.p.practice()),z)
    truth = np.broadcast_to(sim.TWIST[:,None],scaled.shape)
    choices = dict(scaled=scaled,nearest=nearest,reverse=-scaled,exact=truth)
    choices.update({f'fixed{k}':np.full_like(scaled,k) for k in sim.ACTIONS})
    common = np.all(valid,axis=0)
    panels = dict(later=np.arange(96)<55,earned=np.arange(96)>=55)
    groups = dict(novel=truth!=0,inside=abs(truth)==1,outside=abs(truth)==3,neutral=truth==0)
    sections = {}
    for panel,ix in panels.items():
        sections[panel] = {}
        for key,mask in groups.items():
            sub = ix&mask&common
            a,b = win[sub],stable[sub]
            stay = b[:,3]
            metrics = {}
            for name,move in choices.items():
                steps = move[sub]
                err = abs(steps-truth[sub])
                row = np.arange(len(steps))
                y,pair = a[row,steps+3],b[row,steps+3]
                metrics[name] = dict(n=len(row),legal=int(y.sum()),stable=int(pair.sum()),
                         added=int((pair&~stay).sum()),lost=int((~pair&stay).sum()),
                         matched=int((err==0).sum()),mae_rad=float(err.mean()*.06))
            metrics['any'] = dict(legal=int(a.any(1).sum()),stable=int(b.any(1).sum()))
            sections[panel][key] = metrics
    criteria,advance = assess(sections)
    files = [ROOT/f'trials-{i}.json' for i in range(len(info))]
    files.extend([Path(__file__),Path(rel.__file__),Path(rel.p.__file__),rel.ROOT/'results.json'])
    return dict(criteria=criteria,advance=advance,sections=sections,excluded=np.flatnonzero(~common).tolist(),
                scaled=scaled.tolist(),nearest=nearest.tolist(),valid=int(np.isfinite(z).all(-1).sum()),
                launch=launch.tolist(),estimate=np.where(np.isfinite(inverse),inverse,None).tolist(),
                cpu=sum(x['cpu'] for x in info),trials=int(valid.sum()*7+2*win.sum()),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    start = process_time()
    d = report()
    _write(ROOT/'results.json',d)
    print(d['criteria'],d['advance'],d['excluded'],d['valid'],d['cpu'],d['trials'],process_time()-start)
    for panel,groups in d['sections'].items():
        for key,r in groups.items():
            print(panel,key,'match',r['scaled']['matched'],*(f"{x} {r[x]['legal']}/{r[x]['stable']}" for x in
                  ('fixed0','nearest','scaled','exact','any')))
