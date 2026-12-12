"""Fit one fast-right preparation under raw-drive limits and refreshed motor feedback."""
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import tt1100_saturation as C
from .tt4_transfer_trial import _hash, _read, _write

E,V = C.E,C.V
R,X,Y = E.R,E.X,E.Y
ROOT = Path('artifacts/tt1101_shared_preparation')
PLAN = ROOT/'protocol.json'
OUT = ROOT/'fits.npz'
POLICY = ROOT/'movement.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert _read(E.ROOT/'summary.json')['advance']
    files = [Path(__file__),C.PLAN,E.PLAN,E.OUT,E.ROOT/'summary.json',Path(R.__file__),
             Path(C.__file__),Path(E.__file__),Path(V.__file__),Path(R.A.__file__),
             R.K.O.MAP,R.K.S.MODEL,R.A.B.V.P.RESPONSE]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        seed=11011212,method='All eight TT1100 practice shots. Learn one four-control '
        'joint-drive adjustment. Compare uniform activation and two incoming speed '
        'ramps informed by training. Seed from the three nonzero TT1036 early edits. '
        'TT1038 with measured encoder residuals ranks 4 rounds of 96 common variations '
        'under fixed historical camera and raw +10 tail. Recompute +10 from the changed '
        'body for every shortlisted movement with TT1105 before selection. Compare '
        'the top three distinct offers per activation schedule with four paired '
        'prefix perturbations each. Require preservation of original returns during '
        'practice. Rank by number of stable rescues, total wins, low disturbance. '
        'A learner only multiplies the one learned four-tick program by an optical '
        'gain at +6. Recalculate ordinary raw drive at each camera update and add '
        'the edit before the single controller clip. No change after +9.',
        gate='Advance to matched native verification if at least three of six original '
        'failures saved including two stable under six or more of eight perturbations, '
        'both wins retained and reversed correction inferior. All original +10 inputs '
        'and awards must reproduce. No game credit.'))


def strength(mode,x):
    if mode==0:
        return 1.
    low,high = ((4.35,4.80) if mode==1 else (4.5,4.68))
    return float(np.clip((-x[4]-low)/(high-low),0.,1.))


def adjustment(move,x,policy):
    if not E.eligible(move,x):
        return None
    amount = strength(policy['mode'],x)
    return amount*np.array(policy['program']) if amount>0. else None


def act(move,j,x,q,prev,ref,limits,u,policy):
    if j==6:
        move.preparation = adjustment(move,x,policy)
    if 6<=j<10 and move.preparation is not None:
        d = move.d[j]+move.preparation[j-6]
        return move.m.actor.act('optical',d,q,prev,ref,limits)
    return u


class Select(Y.Select):
    def step(self,j,x,q,prev,ref,limits):
        u = super().step(j,x,q,prev,ref,limits)
        return act(self,j,x,q,prev,ref,limits,u,self.m.preparation)


def select_cases(m,a,sim):
    cases = []
    for i,cut,p,hint,paid,touching in C.training(m):
        cut.restore(a)
        with V.referee(touching):
            row = R.measure(sim,cut.args,p['raw'])
        assert row['legal']==paid
        context = R.incoming(row,6,p['x8'])
        cases.append(dict(i=i,cut=cut,p=p,hint=hint,paid=paid,touching=touching,
                          row=row,context=context))
    return cases


def costs(model,cases,deltas,scale):
    score = []
    for c,s in zip(cases,scale,strict=True):
        d = np.repeat(c['p']['raw'][None],len(deltas)+1,axis=0)
        d[1:,:4] += s*deltas
        effect = R.predict(model,c['cut'].args,c['row'],d,c['context'],True)
        z = R.objective(effect)
        score.append(np.log1p(z[1:])-(np.log1p(z[0]) if c['paid'] else 0.))
    loss = np.array(score)
    preserve = np.array([c['paid'] for c in cases])
    return (loss[~preserve].mean(0)+1.1*np.maximum(loss[preserve],0.).mean(0)
            +.025*np.mean(deltas**2,axis=(1,2)))


def search(model,cases,scale,rng):
    hints = np.stack([c['hint'] for c in cases if np.any(c['hint'])])
    mean = hints.mean(0)
    shape = np.column_stack([np.ones(4),np.linspace(-1.,1.,4)])
    spread = .25**2*np.eye(10)
    elite = np.concatenate([hints,mean[None]])
    candidates = [np.zeros_like(mean),*hints,mean,.75*mean,1.25*mean]
    for _ in range(4):
        z = rng.normal(size=(48,10))@np.linalg.cholesky(spread).T
        steps = shape@np.concatenate([z,-z]).reshape(-1,2,5)
        batch = np.clip(np.concatenate([elite,mean+steps]),-1.4,1.4)
        order = np.argsort(costs(model,cases,batch,scale))
        elite = batch[order[:10]]
        mean = elite.mean(0)
        est = (np.linalg.pinv(shape)@elite).reshape(len(elite),-1)
        spread = .35*spread+.65*np.cov(est.T)+.025**2*np.eye(10)
        candidates.extend([elite[0],mean])
    return np.clip(np.stack(candidates),-1.4,1.4)


def evaluate(cases,a,m,sim,programs,scale):
    legal,fixed = [],[]
    for c,s in zip(cases,scale,strict=True):
        c['cut'].restore(a)
        changes = programs*s
        d = np.repeat(c['p']['raw'][None],len(programs),axis=0)
        d[:,:4] += changes
        with V.referee(c['touching']):
            old = E.traced(sim,c['cut'].args,d)
            valid = np.isfinite(old['trace'][:,4,6])
            y = np.zeros(len(programs),bool)
            if valid.any():
                tail,err = E.refresh(m,c['p'],old['trace'][valid])
                d[valid,4:14] = tail
                new = E.traced(sim,c['cut'].args,d[valid])
                y[valid] = new['legal']
                if not np.any(programs[0]):
                    assert valid[0] and err[0]<1e-11 and y[0]==c['paid']
        legal.append(y)
        fixed.append(old['legal'])
    return np.stack(legal,axis=1),np.stack(fixed,axis=1)


def run():
    for f in (PLAN,C.PLAN,E.PLAN):
        assert all(_hash(Path(k))==v for k,v in _read(f)['pins'].items())
    begin = process_time()
    rng = np.random.default_rng(_read(PLAN)['seed'])
    a,m,model = X.F._world(0),Y.motor('early'),R.A.model()
    records,finalists = [],[]
    with Y.course(a),Y.G.S.C.NEAR.local.partner.enabled([]):
        sim = X.F._env(a).engine.predict
        cases = select_cases(m,a,sim)
        paid = np.array([c['paid'] for c in cases],bool)
        assert len(cases)==8 and paid.sum()==2
        noise = rng.normal(0.,.025,(4,4,5))
        aug = np.concatenate([np.zeros((1,4,5)),noise,-noise])
        for mode in range(3):
            scale = np.array([strength(mode,c['p']['cue']) for c in cases])
            z = search(model,cases,scale,rng)
            y,fixed = evaluate(cases,a,m,sim,z,scale)
            kept = y[:,paid].all(1)
            rank = 20.*kept+y.sum(1)-.05*np.linalg.norm(z,axis=(1,2))
            ids = []
            for k in np.argsort(-rank):
                if all(np.linalg.norm(z[j]-z[k])>.1 for j in ids):
                    ids.append(int(k))
                if len(ids)==3:
                    break
            assert len(ids)==3
            selected = z[ids]
            test = (selected[:,None]+aug).reshape(-1,4,5)
            val,_ = evaluate(cases,a,m,sim,test,scale)
            val = val.reshape(len(ids),len(aug),len(cases))
            np.testing.assert_array_equal(val[:,0],y[ids])
            for h,j in enumerate(ids):
                stable = (val[h,1:].sum(0)>=6)&y[j]
                keep = bool(stable[paid].all())
                quality = (keep,int(stable[~paid].sum()),int(y[j].sum()),
                           float(val[h].mean()),-float(np.linalg.norm(z[j])))
                finalists.append((quality,mode,h,j))
                print(mode,j,quality,flush=True)
            records.append(dict(scale=scale,programs=z,legal=y,fixed=fixed,ids=ids,validation=val))
        quality,mode,h,j = max(finalists)
        best = records[mode]
        winner = best['programs'][j]
        reverse,_ = evaluate(cases,a,m,sim,-winner[None],best['scale'])
    idx = np.array([c['i'] for c in cases])
    data = {k:np.stack([r[k] for r in records]) for k in records[0]}
    np.savez_compressed(OUT,**data,index=idx,paid=paid,noise=noise,reversed=reverse[0])
    _write(POLICY,dict(protocol=_hash(PLAN),mode=mode,program=winner.tolist()))
    keep,stable,wins,_,_ = quality
    ok = keep and stable>=2 and wins>=5 and reverse.sum()<wins
    s = dict(protocol=_hash(PLAN),data=_hash(OUT),policy=_hash(POLICY),mode=mode,candidate=j,
             finalist=h,case=idx.tolist(),saved=idx[best['legal'][j]&~paid].tolist(),paid=int(paid.sum()),
             stable=stable,kept=keep,wins=wins,reversed=int(reverse.sum()),
             fixed=int(best['fixed'][j].sum()),advance=bool(ok),cpu=process_time()-begin)
    print(s)
    _write(ROOT/'summary.json',s)


if __name__=='__main__':
    for mode in sys.argv[1:]:
        globals()[mode]()
