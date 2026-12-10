"""Fixed optical/body feedback family for physical parameter-space search around TT553."""
from itertools import combinations_with_replacement
from pathlib import Path
from time import process_time

import numpy as np

from . import tt395_optical_board as board, tt553_preference_fit as F
from .tt4_transfer_trial import _read, _hash

A=Path('artifacts/tt559_learner_body')
B=Path('artifacts/tt561_signed_advantage')
MOTOR_LIMIT=.057


class Blade:
    """Fixed prior encoder map calibrated optically, not the simulation body."""
    def __init__(self):
        with np.load(board.MAP) as m:
            self.center=m['median'];self.scale=m['scale'];degree=int(m['degree']);w=m['w']
        self.terms=np.asarray([[sum(k==j for k in col) for j in range(5)]
                                for d in range(degree+1) for col in combinations_with_replacement(range(5),d)])
        self.w=w[:,:3]

    def center_at(self,q):
        x=np.clip((np.asarray(q)[:5]-self.center)/self.scale,-3.,3.)
        return np.prod(x[None,:]**self.terms,axis=1)@self.w


def state_features(blade,x,q,prior_q):
    f=np.asarray(x);p=blade.center_at(q)
    v=0. if prior_q is None else 60.*(p[1]-blade.center_at(prior_q)[1])
    return np.r_[1.,np.tanh([(f[0]-p[0])/.18,(f[2]-p[2])/.14,(v-f[4]-3.2)/1.2])]


def arrived_samples():
    """Factual motor pairs from earlier practice, reduced to current features."""
    blade=Blade();examples=[];files={F.TRAIN,board.MAP,A/'protocol.json',A/'actual-relative-outcomes.json',
                                       B/'protocol.json',B/'observed-advantage.json.gz'}
    train=_read(F.TRAIN)
    basis_rows=[]
    source_ids=set()
    for e in train['lessons']:
        if e['value']<=0. or not e['samples']:continue
        z=np.asarray([v['delta'] for v in e['samples']])
        basis_rows.extend(z/np.sqrt(len(z)));source_ids.add(e['id'])
    p=_read(A/'protocol.json');s=_read(A/'actual-relative-outcomes.json')
    for c,r in zip(p['cases'],s['rows'],strict=True):
        kind=r['preferred']
        if not kind or r['known_regression']:continue
        f=A/f"{c['index']:02}-{c['id']}-{kind}.json.gz";q=_read(f)
        if q['advantage'] is None or q['advantage']<=0. or not q['matched']:raise ValueError('Use actual TT559 favorable changes')
        rows=[]
        for v in q['public_issued']:
            delta=np.asarray(v['issued'])[:5]-np.asarray(v['base'])[:5]
            if np.max(abs(delta))<.012:continue
            prior=np.asarray(v['q']).copy();prior[:5]-=.05*np.asarray(v['feature'][16:21])
            rows.append((state_features(blade,v['x'],v['q'],prior),delta))
        if rows:
            examples.append((q['id'],'TT559',rows));source_ids.add(q['id']);files.add(f)
    for i,r in enumerate(_read(B/'observed-advantage.json.gz')['rows']):
        if not r['exact'] or not r['material'] or r['value'] is None or r['value']<=0.:continue
        paths=[B/f'practice-{i:02d}-{k}.json.gz' for k in ('old','probe')]
        a,b=map(_read,paths);cut=b['cut'];t=cut['t']
        raw=np.asarray(b['actions'][t:t+8])[:,:5]-np.asarray(a['actions'][t:t+8])[:,:5]
        g=np.flatnonzero(np.max(abs(raw),axis=1)>.025)
        if not len(g):continue
        prior=np.asarray(cut['q']).copy();prior[:5]-=.05*np.asarray(cut['key'][16:21])
        # Cue features and the first real changed signed action, never a timed stroke array.
        rows=[(state_features(blade,cut['x'],cut['q'],prior),raw[g[0]])]
        examples.append((r['id'],'TT561',rows));files.update(paths);source_ids.add(r['id'])
    for _,_,r in examples:
        basis_rows.extend(np.asarray([d for _,d in r])/np.sqrt(len(r)))
    return np.asarray(basis_rows),examples,source_ids,sorted(files)


def proposal_basis(seed):
    rows,examples,ids,paths=arrived_samples()
    tags={source:sum(k==source for _,k,_ in examples) for source in ('TT559','TT561')}
    if not all(tags.values()):raise ValueError('Need both reached actual movement banks')
    _,sig,vt=np.linalg.svd(rows,full_matrices=False)
    axes=vt[:3].T
    for k in range(3):
        if axes[np.argmax(abs(axes[:,k])),k]<0.:axes[:,k]*=-1.
    features=[];act=[]
    for _,_,r in examples:
        n=np.sqrt(len(r))
        for f,d in r:
            features.append(f/n);act.append((d@axes)/n)
    X,Y=np.asarray(features),np.asarray(act)
    beta=np.linalg.solve(X.T@X+.5*np.eye(4),X.T@Y).T
    informed=beta.ravel();informed/=np.linalg.norm(informed)
    vectors=[informed]
    rng=np.random.default_rng(seed)
    for _ in range(3):
        v=rng.normal(size=12)
        for b in vectors:v-=v@b*b
        vectors.append(v/np.linalg.norm(v))
    return dict(axes=axes.tolist(),directions=np.asarray(vectors).reshape(4,3,4).tolist(),
                scale=.090,coefficient_cap=MOTOR_LIMIT,prior_release_ids=sorted(ids),
                prior_pairs=tags,variance_top3=float(np.sum(sig[:3]**2)/np.sum(sig**2)),
                source_paths={str(f):_hash(f) for f in paths},
                detail='Uncentered equal-release physical motor-mode SVD. One direction from ridge on current '
                       'optic plus encoder-blade-relative features of actual beneficial TT559 and TT561 changes. '
                       'Three seeded directions are orthogonal to this direction and each other.')


class Actor:
    def __init__(self,params,axes,record=False):
        self.base=F.Player('learned');self.params=np.asarray(params);self.axes=np.asarray(axes)
        self.learned=bool(np.any(self.params));self.blade=Blade() if self.learned else None
        self.public=[] if record else None
        self.incoming=False;self.unlocked=False;self.prev=None
        self.t=0;self.first=None;self.changes=0;self.peak=0.;self.compute=0.

    @property
    def onsets(self):return self.base.onsets
    @property
    def fallback(self):return self.base.fallback
    @property
    def cpu(self):return self.base.cpu+self.compute

    def command(self,x,q,ref,stride,lo,hi):
        u=self.base.command(x,q,ref,stride,lo,hi);now=process_time()
        if self.public is not None:self.public.append(None if x is None else x.tolist())
        if self.learned and x is not None:
            y,vy=float(x[1]),float(x[4]);inward=vy<-1.1 and y<-.51
            self.incoming=self.incoming or inward
            if self.incoming and vy>.85 and y>-.38:self.unlocked=True
            if self.unlocked and vy<-.90 and -1.53<y<-.47:
                rise=np.clip((-.47-y)/.17,0.,1.);fall=np.clip((y+1.53)/.17,0.,1.)
                h=min(rise,fall);h=h*h*(3.-2.*h)
                z=h*np.clip(self.axes@self.params@state_features(self.blade,x,q,self.prev),-MOTOR_LIMIT,MOTOR_LIMIT)
                out=u.copy();out[:5]=F.R.rails.limit_signed(u[:5]+z,ref[:5],stride[:5],lo[:5],hi[:5])
                gap=float(max(abs(out-u)))
                if gap>0. and self.first is None:self.first=self.t
                self.changes+=int(gap>=.02);self.peak=max(self.peak,gap)
                u=out
        self.prev=q.copy();self.t+=1;self.compute+=process_time()-now
        return u
