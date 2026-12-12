"""Predict signed error using the currently prepared movement before releasing it."""
import json
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import tt1218_release_forecast as prior, tt1205_blocked_feed as corrected
from .tt4_transfer_trial import _read, _write, _hash

P = prior.P
control = prior.control
ROOT = Path('artifacts/tt1240_early_forecast')
PLAN = ROOT/'protocol.json'
TRAIN = (957,969,994)
RAPID = (1187,1205)


def design():
    p = _read(prior.PLAN)
    games = [f for f in p['games'] if not f.startswith('artifacts/tt1203_')]
    games += [str(corrected.path(i)) for i in range(12)]
    files = [ROOT/'initial-protocol.json',Path(__file__),Path(prior.__file__),Path(corrected.__file__),
             prior.PLAN, corrected.PLAN, corrected.ROOT/'summary.json'] + list(map(Path,games))
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    _write(PLAN,dict(games=games,pins=p['pins'],
      method='TT957, TT969 prior and TT994 prior fit. Keep TT1187 and the corrected TT1205 '
             'prior games separate. Inspect other TT919, TT934 and TT962 historical slow shots '
             'for retention too. Use first sight from +10 through +19 when the public TT766 '
             'time to y=-1.53 is over 6.5 but at most 10.5 controls. Forecast the ten '
             'already prepared drives once. Estimate across-face and shaft offset at the first '
             'plane crossing, nearest approach in the horizon if absent. Compare a ridge residual '
             'trained on every measured error, wins only and an unadjusted forecast. Target is '
             'same incoming optical arc against observed later encoders of the original player. '
             'Known historical results and launch families. No fit on evaluation games.',
      decision='Primary all-error fit. Protect wins by requiring predicted radius above at least '
             '95 mm and above the largest leave-launch-out predicted radius on any training win. '
             'Inspect coverage, sign and retention before issuing any motor changes.'))


def trigger(j,x):
    return 10<=j<20 and x is not None and x[4]<-.85 and x[5]>-1.5 and 6.5<control.D.remaining(x)<=10.5


def onset(h):
    for j in range(10,min(20,len(h))):
        x=h[j]['x']
        if x is None:
            continue
        if x[4]>.85 or (x[4]<-.85 and control.D.remaining(x)<=6.5):
            break
        if trigger(j,x):
            return j
    return None


def geometry(arm,x,path):
    q=np.asarray(path)
    pose=arm.pose(q)
    time=np.arange(len(q))[:,None]/60
    diff=x[:3]+time*x[3:]-[0.,0.,4.905]*time**2-pose[:,:3]
    normal=pose[:,3:]
    shaft=P.model.basis(q,*arm.sign)[:,:,9]
    across=np.cross(normal,shaft)
    gap=np.sum(diff*normal,axis=1)
    gap=gap*np.sign(gap[0])-.026
    crossings=np.flatnonzero((gap[:-1]>0.) & (gap[1:]<=0.))
    if not crossings.size:
        j=int(np.argmin(abs(gap)))
        u=0.
    else:
        j=int(crossings[0])
        u=gap[j]/(gap[j]-gap[j+1])
    def blend(v):
        return (1.-u)*v[j]+u*v[min(j+1,len(q)-1)]
    axes=blend(np.stack((shaft,across),axis=1))
    pred=1000.*blend(np.stack([np.sum(diff*v,axis=1) for v in (shaft,across)],axis=1))
    return float(j+u),pred,axes,float(blend(gap)*1000.)


def forecast(arm,m,x,q,previous,ref):
    d=m.free(x)
    _,_,path=m.predict(x,q,previous,ref,d)
    t,error,axes,gap=geometry(arm,x,path)
    key=np.r_[1.,error/76.,(t-8.)/3.,gap/100.,x[0]/.30,x[3],x[5]]
    return d,path,t,error,axes,key


def model(m,early,x):
    return m.early if early else m.extra if control.H.high(x) else m


def examples(motor,arm,files):
    used=set()
    for f in files:
        study=int(f.split('/tt')[1].split('_')[0])
        game=_read(Path(f))
        for point,pt in enumerate(game['points']):
            launch=pt['card']['id']
            assert launch not in used
            used.add(launch)
            for leg,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                if study==1205 and game['rulings'][point]=='blocked' and leg==len(pt['windows'])-1:
                    continue
                e=c.get('eligibility') or {}
                if not e.get('slow'):
                    continue
                h=w['ticks']
                j=onset(h)
                row=dict(study=study,launch=launch,file=f,point=point,leg=leg,paid=c['legal'],
                         early=bool(e.get('early')), j=j,release=e.get('release'))
                if j is not None:
                    assert row['release'] is None or j<row['release']
                    m=model(motor,row['early'],h[10]['x'])
                    args=(h[j]['q'],h[j-1]['q'],h[j]['ref'])
                    d,path,t,error,axes,key=forecast(arm,m,h[j]['x'],*args)
                    u=m.actor.act('optical',d[0],*args,m.limits)
                    assert u.tolist()==pt['actions'][w['t']+j]
                    y=P.intercept(arm,h[j:])
                    row.update(base=error.tolist(),t=t,key=key.tolist(),target=None if y is None else y.tolist())
                yield row


def fit(rows,wins=False,exclude=None):
    items=[r for r in rows if r.get('target') is not None and (not wins or r['paid']) and r['launch']!=exclude]
    x=np.array([r['key'] for r in items])
    y=np.array([np.subtract(r['target'],r['base']) for r in items])
    return np.linalg.solve(x.T@x+3.*np.eye(x.shape[1]),x.T@y)


def name(r):
    return 'train' if r['study'] in TRAIN else 'rapid' if r['study'] in RAPID else 'other'


def score(rows,floor):
    usable=[r for r in rows if r.get('target') is not None]
    def error(k):
        a=[r for r in rows if r['j'] is not None and np.linalg.norm(r[k])>floor]
        return dict(mm=float(np.mean([np.linalg.norm(np.subtract(r['target'],r[k])) for r in usable])),
                    alerts=len(a),wins=sum(r['paid'] for r in a))
    return dict(n=len(rows),legal=sum(r['paid'] for r in rows),usable=len(usable),
                **{k:error(k) for k in ('base','all','wins')})


def run():
    start=process_time()
    p=_read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    rows=list(examples(control.N.T.motor('prior'),P.model.Arm(),p['games']))
    train=[r for r in rows if name(r)=='train']
    weights={k:fit(train,k=='wins') for k in ('all','wins')}
    for r in rows:
        if r['j'] is not None:
            for k in weights:
                w=fit(train,k=='wins',r['launch']) if name(r)=='train' else weights[k]
                r[k]=(r['base']+r['key']@w).tolist()
    floor=max(95.,max(np.linalg.norm(r['all']) for r in train if r['j'] is not None and r['paid']))
    scores={k:score([r for r in rows if name(r)==k],floor) for k in ('train','rapid','other')}
    for r in rows:
        if name(r)!='train' and r['j'] is not None:
            print(r['study'],r['launch'],r['leg'],int(r['paid']),r['j'],r['release'],round(r['t'],2),
                  np.rint(r['base']),np.rint(r['all']),np.rint(r['target']) if r['target'] else None,
                  int(np.linalg.norm(r['all'])>floor))
    print(floor,scores,process_time()-start)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,weights={k:w.tolist() for k,w in weights.items()},
           threshold=float(floor),scores=scores,cpu=process_time()-start))


if __name__=='__main__':
    for step in sys.argv[1:]:
        {'design':design,'run':run}[step]()
