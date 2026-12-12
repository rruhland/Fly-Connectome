"""Condition the remainder of a joint stroke on surprise at the sixth control."""
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import tt1546_early_alert as A, tt1600_late_cuts as C, tt1607_repeated_cuts as B
from .tt4_transfer_trial import _read, _write, _hash

D, H, P, M = C.D, C.H, C.P, A.A
ROOT = Path('artifacts/tt1680_intent')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'observations.npz'
GRID = [(w,r) for w in (.55,1.1,2.) for r in (.01,.1,.5)]
ROLES = ['prior','onset','body','frozen','online','always']
PANELS = ('1502','1507','1543','1605')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    cfg = _read(M.PLAN)
    pins = cfg['pins'].copy()
    files = [Path(m.__file__) for m in (A,A.R,M,M.M,D,H,C,B,P,P.E)]
    files += [Path(__file__),M.PLAN,M.M.PLAN,M.BANK,P.V.C.L.F.CPP]
    for source in (D,H,C,B):
        files += [source.PLAN,source.DATA,source.ROOT/'summary.json']
        files += [Path(r['f']) for r in _read(source.ROOT/'summary.json')['rows']]
    early, release, ids = [],[],[]
    with np.load(M.BANK) as train:
        x,path = train['x'],train['path'][:,6:]
        for r in _read(M.M.PLAN)['train']:
            if r['launch'] not in cfg['launches']:
                continue
            f = Path(r['source'])
            assert _hash(f)==pins[str(f)]
            d = _read(f)
            pt = d.get('points',[d.get('point')])[r['point']]
            assert A.R.finger(pt['shot'])==r['fingerprint']
            for w,credit in zip(pt['windows'],pt['credit'],strict=True):
                t = w['ticks']
                if not credit['legal'] or not t[0]['x'] or t[0]['x'][4]>=-2 or len(t)<21:
                    continue
                onset,y = A.key(t[:7],cfg['center'])
                np.testing.assert_array_equal(x[len(early)],onset)
                early.append(y)
                ids.append(r['launch'])
                release.append(r['fingerprint'])
        np.testing.assert_array_equal(ids,train['ids'])
    np.savez_compressed(DATA,x=x,path=path,y=early)
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files+[DATA]})
    _write(PLAN,dict(pins=pins,center=cfg['center'],n=len(ids),launches=sorted(set(ids)),
        release=sorted(set(release)),roles=ROLES,grid=GRID,panels=PANELS,
        method='Fit a conditional mean joint trajectory from TT1453 successes. '
        'Preserve onset weights and phase. Add a clipped linear innovation '
        'at +6, using the local covariance of delayed observations and references. '
        'On TT1430 select width and ridge by ungated legal count, first tie. '
        'Apply TT1546 alert above .5 trained only on mixed, launch and release '
        'excluded in development. On later cuts learn from chosen wins by '
        'appending issued trajectories, carrying forward in panel and file order. '
        'Use only camera and body at execution. Reissue prior separately for '
        'grading. Fixed historical approaches, no continued play claim.',
        gate='Online must earn at least three net on 92 later deliveries, '
        'displace at most two wins and beat gated onset, body and frozen.'))


class Intent:
    """Remember a reference curve, predicted sensory state and local correction gains."""

    def __init__(self,data,onset,width):
        x,y,path = data
        logits = -np.sum((x-onset)**2,axis=1)/(2*width**2)
        weights = np.exp(logits-logits.max())
        weights /= weights.sum()
        paths = path.reshape(len(x),-1)
        self.schedule = (weights@paths).reshape(14,5)
        self.expected = weights@y
        delta = y-self.expected
        self.cov = (delta.T*weights)@delta
        self.cross = (delta.T*weights)@(paths-self.schedule.ravel())

    def correct(self,obs,ridge,body=False):
        s = slice(5 if body else 0,None)
        cov = self.cov[s,s]
        surprise = obs[s]-self.expected[s]
        gain = np.linalg.solve(cov+ridge*np.eye(len(cov)),self.cross[s])
        return self.schedule+np.clip((surprise@gain).reshape(14,5),-.15,.15)


def drive(goals,ref,limits):
    step,lo,hi = limits[:,:5]
    out = np.zeros((len(goals),32,5))
    now = np.asarray(ref[:5])
    for j,target in enumerate(np.clip(goals,lo,hi).swapaxes(0,1)):
        out[:,j] = np.clip((target-now)/step,-.8,.8)
        now = now+step*out[:,j]
    return out


def feedback(data,x,y,ref,step,moves,sign,center,legal):
    """Add a single chosen, successful command trajectory after the award."""
    if not legal:
        return data
    path = ref[:5]+np.cumsum(moves[:14]*step[:5],axis=0)
    return tuple(np.concatenate([a,[v]]) for a,v in zip(data,(x,y,M.fold(path,sign,center)),strict=True))


def cases(m):
    for source,name in ((D,'mixed'),(H,None),(C,None),(B,'1605')):
        if name:
            for r,pt,w,c,l in source.load(m,6):
                yield name,dict(r,exit=r['checks'][-1]['exit']),pt,w,c,l
        else:
            for r,c in source.load(m):
                pt = D.read(Path(r['f']))['points'][r['j']]
                yield r['panel'],r,pt,pt['windows'][r['k']],c,r['latch']


def stats(rows):
    y = np.array([r['legal'] for r in rows])
    return dict(n=len(rows),legal=y.sum(0).tolist(),saved=(~y[:,:1]&y).sum(0).tolist(),
                lost=(y[:,:1]&~y).sum(0).tolist(),retained=(y[:,:1]&y).sum(0).tolist())


def report(mixed,rows):
    counts = np.array([r['scores'] for r in mixed]).sum(0)
    k = int(np.argmax(counts))
    scores = {p:stats([r for r in rows if r['panel']==p]) for p in PANELS}
    v = stats(rows)
    n = v['legal']
    return dict(grid=counts.tolist(),choice=list(GRID[k]),mixed=stats(mixed),panels=scores,
        transfer=v,revisions=sum(r['revision']>1.e-10 for r in rows),
        updates=sum(r['legal'][4] for r in rows),
        passed=n[4]>=n[0]+3 and v['lost'][4]<=2 and n[4]>max(n[1:4]))


def run(slot):
    start = process_time()
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    center = p['center']
    with np.load(DATA) as f:
        memory = train = tuple(f[k] for k in ('x','y','path'))
    items = list(cases(m))
    features = [A.case(pt,r['leg'],center) for _,r,pt,w,c,l in items]
    for key in ('launch','release'):
        dev = {t[key] for t in features[:82]}
        transfer = {t[key] for t in features[82:]}
        assert dev.isdisjoint(transfer)
        assert set(p['launches' if key=='launch' else key]).isdisjoint(dev|transfer)
    mixed,rows = [],[]
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for i,((panel,r,pt,w,c,l),t) in enumerate(zip(items,features,strict=True)):
            tick = w['ticks'][6]
            ref = np.array(tick['ref'])
            x,y = np.array(t['onset']),np.array(t['early'])
            sign = M.side(w['ticks'][0]['x'])
            past = [z for z in features[:82] if z['launch']!=t['launch'] and z['release']!=t['release']]
            alert = A.predict(past,dict(early=y))
            if panel=='mixed':
                paths = []
                for width,ridge in GRID:
                    intent = Intent(train,x,width)
                    paths += [intent.schedule,intent.correct(y,ridge,True),intent.correct(y,ridge)]
            else:
                if not rows:
                    k = int(np.argmax(np.sum([u['scores'] for u in mixed],axis=0)))
                    width,ridge = GRID[k]
                    print('mixed',GRID[k],flush=True)
                intent = Intent(train,x,width)
                paths = [intent.schedule,intent.correct(y,ridge,True),intent.correct(y,ridge),
                         Intent(memory,x,width).correct(y,ridge)]
            actions = drive(M.fold(paths,sign,center),ref,m.limits)
            tape = D.tape(pt,w['t']+6)
            z = D.score(a,sim,c,l,np.concatenate([[tape],actions]))
            assert z['legal'][0]==r['paid'] and bool(z['approach'][0,18])==r['touched']
            if r['touched']:
                np.testing.assert_allclose(z['exit'][0,2:5],r['exit'],rtol=0,atol=1.e-7)
            record = dict(panel=panel,prefix=r['prefix'],launch=t['launch'],release=t['release'],alert=alert)
            if panel=='mixed':
                mixed.append(dict(record,result=z['legal'].tolist(),scores=z['legal'][3::3].tolist()))
            else:
                idx = [0,1,2,3,4,4] if alert>.5 else [0,0,0,0,0,4]
                legal = z['legal'][idx].tolist()
                selected = actions[3] if alert>.5 else tape
                if alert<=.5:
                    selected = tape.copy()
                    selected[len(w['ticks'])-6:] = 0.
                rows.append(dict(record,legal=legal,n=len(memory[0]),
                    revision=float(abs(actions[3]-actions[2]).max()) if alert>.5 else 0.))
                memory = feedback(memory,x,y,ref,m.limits[0],selected,sign,center,legal[4])
            if i%30==0:
                print(panel,i,round(process_time()-start,1),flush=True)
    assert len(mixed)==82 and len(rows)==92
    for t in mixed:
        idx = [0,3*k+1,3*k+2,3*k+3,3*k+3] if t['alert']>.5 else [0]*5
        t['legal'] = [t['result'][j] for j in idx+[3*k+3]]
    result = report(mixed,rows)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),mixed=mixed,rows=rows,
        result=result,cpu=process_time()-start))
    print(result)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
