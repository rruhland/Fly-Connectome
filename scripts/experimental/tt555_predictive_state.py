"""Fit useful predictive features from physically executed direct-player histories."""
import argparse
from pathlib import Path

import numpy as np

from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt555_predictive_state')
PLAN=ROOT/'fit-protocol.json'
MODEL=ROOT/'predictive-state.npz'
STATS=ROOT/'prediction-tests.json'
SEED=5551214
K=12
DEPTH=7
HORIZONS=(3,7)
HEADS=('opt3','opt7','body3','body7')
DIRS=('tt521_shadow_reference/full-streaks','tt527_shadow_replication',
      'tt530_role_crossover/fresh','tt534_camera_selector/independent')
POS_SCALE=np.array([.18,.7,.15,.9,1.7,1.5])
ORIGIN=np.array([0.,-1.,.98,0.,-3.5,0.])
AGE_ZERO=np.zeros(5)
LAMBDA=.025


def seal():
    if PLAN.exists():return check()
    ROOT.mkdir(exist_ok=True)
    paths=[f for d in DIRS for f in sorted((ROOT.parent/d).glob('streak-*-stock.json.gz'))]
    if len(paths)!=88:raise ValueError('Stock sensor corpus changed')
    p=dict(schema='tt555-predictive-state-of-actual-unassisted-direct-motor',
        sources=[str(f) for f in paths],latent_dimensions=K,past_clocks=DEPTH,
        prediction_horizons=HORIZONS,
        training='Only actual archived stereo, encoders and signed direct actuator controls. At clock t use current '
                 'public input and actual body/command history strictly before t. Target future - causal ballistic/'
                 'encoder-rate extrapolation at three and seven clocks. Missing optical target masks, no zero '
                 'imputation. Group sibling/continuation releases before any partition. No teacher or scored variable in '
                 'the readout or model inputs.',
        comparator='Current optics, encoder rate, reference lag and previous issued action feed the exact same '
                   'dimension/ridge and reduced-rank fit, with per-release held tests. History adds six causal frames '
                   'with independent visibility masks. No future teacher position/velocities in runtime state.',
        objective='Equal-reach testing per held root. Need >=5% lower normalized held RMSE for optical innovation '
                  'and achieved-body innovation, with no >3% deterioration on recorded missed receipts. '
                  'If not supported, do not spend the chronology or tune horizon, width or features. This tests '
                  'a representation only, not successful autonomous motor credit.',
        pins={str(f):_hash(f) for f in [Path(__file__),*paths]})
    # Keep immutable provenance after the archive, irrespective of what
    # movement quality this observation representation can justify.
    _write(PLAN,p)
    return p


def check():
    p=_read(PLAN)
    if any(_hash(Path(k))!=h for k,h in p['pins'].items()):raise ValueError('TT555 fixed observation source changed')
    return p


def packet(x,q,ref,previous_q,previous_u):
    q=np.asarray(q)[:5]
    optical=np.zeros(6) if x is None else (np.asarray(x)-ORIGIN)/POS_SCALE
    motion=np.zeros(5) if previous_q is None else q-np.asarray(previous_q)[:5]
    intended=np.zeros(5) if previous_u is None else np.asarray(previous_u)[:5]
    return np.clip(np.r_[optical,float(x is not None),q/.8,motion/.04,(np.asarray(ref)[:5]-q)/.15,intended/.6],-4.,4.)


def archive(paths):
    stocks=[_read(Path(f)) for f in paths]
    link={}
    def root(x):
        link.setdefault(x,x)
        while link[x]!=x:x=link[x]
        return x
    for z in stocks:
        group=z['points'][0]['card']['id']
        for y in z['points']:
            x,y=root(group),root(y['card']['id'])
            link[max(x,y)]=min(x,y)
    data=[];seen=set()
    for z in stocks:
        group=root(z['points'][0]['card']['id'])
        for p in z['points']:
            i=p['card']['id']
            if i in seen:continue
            seen.add(i)
            frames=p['record']['public_demonstration']
            if len(frames)!=len(p['actions']):raise ValueError('Actual signed-control and observation lengths differ')
            rows=[]
            for t,v in enumerate(frames):
                if v['t']!=t or v['u']!=p['actions'][t]:
                    raise ValueError('Unaligned actually issued actuator tape')
                previous=frames[t-1] if t else {}
                rows.append(packet(v['x'],v['q'],v['ref'],previous.get('q'),previous.get('u')))
            windows=[];actual=p['placements']['delivered']
            for k,o in enumerate(actual):
                start=o['far_contact']['time']*60
                stop=actual[k+1]['far_contact']['time']*60 if k+1<len(actual) else len(frames)
                if o['near_contact'] is not None:
                    stop=min(stop,o['near_contact']['time']*60)
                windows.append((start,stop,bool(o['near_landed'])))
            for j,(start,stop,paid) in enumerate(windows):
                # Both optical parities are allowed. Even subsampling would
                # discard the actual inter-frame propagation problem.
                for t in range(max(DEPTH-1,int(np.ceil(start))),min(len(frames)-max(HORIZONS),int(np.ceil(stop))),2):
                    s=frames[t]['x']
                    if s is None or s[4]>=-1.10 or not -1.47<s[1]<-.47:continue
                    s=np.asarray(s);q=np.asarray(frames[t]['q'])[:5]
                    dq=q-np.asarray(frames[t-1]['q'])[:5]
                    dates={}
                    for k in HORIZONS:
                        later=frames[t+k];y=later['x']
                        dt=k/60.
                        extrap=s+np.r_[dt*s[3:],0.,0.,0.]
                        extrap[2]-=4.9*dt**2;extrap[5]-=9.8*dt
                        if y is not None:
                            dates[f'opt{k}']=(np.asarray(y)-extrap)/np.array([.035,.04,.05,.40,.50,.90])
                        dates[f'body{k}']=(np.asarray(later['q'])[:5]-q-k*dq)/.15
                    data.append(dict(id=i,group=group,leg=j,paid=paid,current=rows[t],
                                     history=np.concatenate(rows[t-DEPTH+1:t+1]),outcome=dates))
    return data


def weights(R):
    g=np.asarray([v['group'] for v in R])
    G,C=np.unique(g,return_counts=True)
    lookup=dict(zip(G,C,strict=True))
    return np.array([1./lookup[i] for i in g])


def pick(R,key):
    return np.asarray([v[key] for v in R])


def ridge(X,Y,w,reg):
    return np.linalg.solve(X.T@(w[:,None]*X)+reg,X.T@(w[:,None]*Y))


def learn(R,key):
    X=pick(R,key);w=weights(R)
    avg=np.average(X,axis=0,weights=w)
    scale=np.sqrt(np.average((X-avg)**2,axis=0,weights=w))
    scale=np.maximum(.06,scale)
    H=np.clip((X-avg)/scale,-5.,5.)
    covariance=H.T@(w[:,None]*H)/w.sum()+.12*np.eye(H.shape[1])
    eig,U=np.linalg.eigh(covariance)
    warm=(U*(1/np.sqrt(eig))[None,:])@U.T
    pooled=[];maps=[]
    for head in HEADS:
        stable=np.array([head in r['outcome'] for r in R])
        Y=np.array([r['outcome'][head] for r in R if head in r['outcome']])
        W=w[stable]
        output_avg=np.average(Y,axis=0,weights=W)
        output_scale=np.maximum(.30,np.sqrt(np.average((Y-output_avg)**2,axis=0,weights=W)))
        cov=H[stable].T@(W[:,None]*(Y-output_avg)/output_scale)/W.sum()
        pooled.append(cov/np.sqrt(Y.shape[1]))
        maps.append((stable,Y,output_avg,W))
    left=np.linalg.svd(warm@np.concatenate(pooled,axis=1),full_matrices=False)[0]
    B=warm@left[:,:K]
    z=H@B
    fits={}
    for head,(take,Y,M,W) in zip(HEADS,maps):
        reg=LAMBDA*W.sum()*np.eye(K)
        fits[head]=(ridge(z[take],Y-M,W,reg),M)
    return avg,scale,B,fits


def score(R,key,m):
    avg,scale,B,fits=m
    X=pick(R,key)
    Z=np.clip((X-avg)/scale,-5.,5.)@B
    result=[]
    for z,r in zip(Z,R,strict=True):
        losses={}
        for head in r['outcome']:
            parser,center=fits[head]
            losses[head]=float(np.mean((z@parser+center-r['outcome'][head])**2))
        result.append(dict(id=r['id'],group=r['group'],leg=r['leg'],paid=r['paid'],losses=losses))
    return result


def metrics(R):
    out={}
    for slice in ('all','own_faults'):
        u=R if slice=='all' else [q for q in R if not q['paid']]
        for kind in ('opt','body'):
            q=[]
            for row in u:
                D=[v for k,v in row['losses'].items() if k.startswith(kind)]
                if D:q.append(dict(group=row['group'],error=np.mean(D)))
            out[f'{slice}_{kind}']=float(np.sqrt(np.average([v['error'] for v in q],weights=weights(q))))
    return out


def normalize(x,m):
    avg,scale,B=m
    return np.clip((np.asarray(x)-avg)/scale,-5.,5.)@B


def run():
    p=seal();data=archive(p['sources'])
    ids=sorted({v['group'] for v in data})
    rng=np.random.default_rng(SEED)
    ordered=[int(i) for i in rng.permutation(ids)]
    curves={k:[] for k in ('current','history')};folds=[]
    for j in range(6):
        H=set(ordered[j::6])
        train=[r for r in data if r['group'] not in H]
        held=[r for r in data if r['group'] in H]
        outcome={}
        for key in curves:
            m=learn(train,key);evaluated=score(held,key,m)
            outcome[key]=metrics(evaluated);curves[key].extend(evaluated)
        folds.append(dict(held_groups=sorted(H),n=len(held),metrics=outcome))
    A={k:metrics(v) for k,v in curves.items()}
    current,history=A['current'],A['history']
    go=bool(all(history[f'all_{k}']<=.95*current[f'all_{k}'] and
             history[f'own_faults_{k}']<=1.03*current[f'own_faults_{k}'] for k in ('opt','body')))
    counts={k:sum(k in r['outcome'] for r in data) for k in HEADS}
    result=dict(rows=len(data),independent_groups=len(ids),distinct_played_ids=len(set(r['id'] for r in data)),
        physical_receipt_keys=len({(r['id'],r['leg']) for r in data}),head_support=counts,
        paid_rows=sum(r['paid'] for r in data),metrics=A,folds=folds,usable_latent=go,plan=_hash(PLAN))
    _write(STATS,result)
    avg,scale,B,fit=learn(data,'history')
    np.savez_compressed(MODEL,center=avg,scale=scale,latent=B,usable=go,
                         **{f'{k}_delta':v[0] for k,v in fit.items()},
                         **{f'{k}_intercept':v[1] for k,v in fit.items()})
    print({k:v for k,v in result.items() if k!='folds'},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('seal','fit'))
    a=p.parse_args()
    if a.stage=='seal':print(len(seal()['sources']))
    else:run()
