"""Compose new continuous motor chunks from an archived ordinary-play corpus."""

from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter
from pathlib import Path
from time import process_time

import numpy as np
from scipy.spatial import cKDTree

from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ROOT=Path('artifacts/tt173_motion_chunks')
SOURCE=Path('artifacts/tt150_paid_center/corpus-expanded.protocol.json')
PLAN=ROOT/'protocol.json'
BANK=ROOT/'public-chunks.npz'
NOTE=ROOT/'corpus.json'
REPORT=ROOT/'feasibility.json'
DT=1/60
STRIDE=5.2*DT
KNOTS=np.linspace(0.,1.,7)
MIN_Y,MAX_Y=-1.09,-.64
SCALE=np.r_[[.14,.12,.076,.52,.86,1.14],.65, np.full(5,.34), np.full(5,.29)]
MODES=('nearest','small','blind','paid')


def register():
    if PLAN.exists():raise FileExistsError('TT173 roster already registered')
    p=_read(SOURCE)
    _write(PLAN,dict(schema='tt173-large-corpus-conditional-motor-chunks-1',manifest=_hash(SOURCE),sources=p['sources'],
        ready=p['ready'],phase_m=[MIN_Y,MAX_Y],knots=KNOTS.tolist(),
        sensor='First stock search in the specified range with an earlier inward public search position on the same offer. Estimate rate from past positions only. Use the issued reference wheel rebuilt from actual signed commands and average preceding actual commands. No saved joint encoders or raw RGB exist in this corpus and none are represented as observed.',
        target='Six future relative joint-reference knots on a duration chosen from that same causal optical velocity. Clip at the later annotated actual first blade impact for supervised labels only, then hold the last previously issued reference; the actor never reads contact or a future label. Evaluate only physically issued precontact targets.',
        split='Shuffle grouped measured release IDs at fixed seed. The held group cannot appear in any fitted corpus variant even across replays. Small-data group contains first capped 32 training releases on an independent fixed draw. At most three proposals per method, no nearest-test copying.',
        method='At matched public state scale, nearest retrieves three existing chunks. Small learns with the same algorithm on 32 training releases. Blind uses all data without paid/missed labels. Paid weights neighboring movement modes with physically paid versus missed outcomes, then locally composes continuous latent spline coefficients. The ordinary candidate budget and physical safeguards must not be weakened in any future trial.',
        gate=dict(minimum_hard_paid=40,minimum_release_groups=20,relative_hard_rms_improvement_over_nearest=.08,
                  require_positive_release_bootstrap_vs_blind=True,require_positive_hard_mean_vs_small=True),
        held_seed=17329601,small_seed=17342617))


def signed(notes):
    if len(notes)<2:return None
    t,p,*other=notes[-1];anchor=None
    for e in reversed(notes[:-1]):
        dt=t-e[0]
        if not 3<=dt<=10 or p[1]>=e[1][1]-.06:continue
        anchor=e;break
    if anchor is None:return None
    dur=(t-anchor[0])*DT
    v=(np.asarray(p)-np.asarray(anchor[1]))/dur
    # A little late-arrival compensation from the known gravity; if an
    # observed bounce just intervened it stays encoded, never invented.
    same=not other or len(anchor)<3 or other[0]==anchor[2]
    if same:v[2]-=4.905*dur
    if not (-8.<v[1]<-1.1 and abs(v[0])<2.6 and abs(v[2])<5.5):return None
    return v


def context(notes,reference,rates,ready):
    if not notes or not MIN_Y<notes[-1][1][1]<=MAX_Y:return None
    v=signed(notes)
    if v is None:return None
    p=np.asarray(notes[-1][1]);h=int(np.clip(round((-1.53-p[1])/(.98*v[1]*DT)),9,16))
    bounce=notes[-1][2] if len(notes[-1])>2 else False
    rates=np.array(rates,dtype=float)
    memory=np.mean(rates[-5:,:5],axis=0) if len(rates) else np.zeros(5)
    # Only these same archived channels are read by all comparison arms.
    f=np.r_[p,v,float(bounce),np.asarray(reference)[:5]-np.asarray(ready)[:5],memory]
    tau=h*DT; deep_x=p[0]+tau*.98*v[0];deep_z=p[2]+tau*v[2]-4.905*tau*tau
    return f/SCALE, h,np.r_[deep_x,deep_z]


def target(ref, at,h,valid):
    times=at+np.minimum(KNOTS*h,valid)
    under=np.floor(times).astype(int); over=np.ceil(times).astype(int)
    weight=times-under
    x=(1.-weight[:,None])*ref[under]+weight[:,None]*ref[over]
    return (x-ref[at])[1:].ravel()


def field_rates(a):
    if (a.ndim != 2 or a.shape[1]!=6 or not np.isfinite(a).all() or np.max(abs(a[:,:5]))>.8000000001):
        raise ValueError('Archived actions are not original bounded SO-101 rate commands')
    return a[:,:5]


def slate(doc):
    for c,row in zip(doc['cards'][:len(doc['rows'])],doc['rows'],strict=True):
        moves=np.asarray(row['actions'],dtype=float)
        a=field_rates(moves);r=np.vstack([np.zeros(5),np.cumsum(a*STRIDE,axis=0)])+np.asarray(doc['ready'])[:5]
        notes=[(int(v['tick']),v['p'],bool(v.get('bounced',False))) for v in row.get('searches',[]) if isinstance(v.get('p'),list) and len(v['p'])==3 and np.isfinite(v['p']).all()]
        clocks=[z[0] for z in notes]
        if any(b<a for a,b in zip(clocks,clocks[1:])):raise ValueError('Search clock regressed')
        offers=row['placements']['delivered']; applied=0
        for leg,o in enumerate(offers):
            if not o['near_bounce'] or not o['far_contact']:continue
            applied+=1
            first=o['far_contact']['time']/DT
            stop=min(len(a), int(np.ceil(o['near_contact']['time']/DT-1.e-8)) if o['near_contact'] else len(a))
            if leg+1<len(offers) and offers[leg+1].get('far_contact'):
                stop=min(stop,int(np.ceil(offers[leg+1]['far_contact']['time']/DT-1.e-8)))
            low,high=bisect_left(clocks,first+1.e-7),bisect_left(clocks,stop)
            for index in range(low,high):
                t=notes[index][0]; f=context(notes[low:index+1],r[t],moves[max(0,t-5):t],doc['ready'])
                if f is None:continue
                X,h,arc=f;valid=min(h,stop-t,len(a)-t)
                if valid<5:continue
                Y=target(r,t,h,valid)
                physical=r[t+np.minimum(np.arange(1,17),valid)]-r[t]
                key=digest_json([o['far_contact'],o['near_bounce'], t, moves[t:t+valid].tolist()])
                yield dict(id=c['id'],tick=t,h=h,valid=valid,paid=bool(o['near_landed']),arc=arc,X=X,Y=Y,physical=physical,
                           key=key,leg=leg,far_tick=int(np.floor(first)),shots_id=row['shot']['id'])
                break
        if applied!=row['score']['opponent']:
            raise ValueError('Matched near bounces disagree with official physical opponent score')


def collect():
    p=_read(PLAN)
    if p['manifest']!=_hash(SOURCE):raise ValueError('Original full-course manifest changed')
    has=set(); cols={k:[] for k in ('id','tick','h','valid','paid','arc','X','Y','physical','leg','source','far_tick')}; receipts=[]; started=process_time()
    for n,meta in enumerate(p['sources']):
        q=Path(meta['source']); old=_read(q)
        if _hash(q)!=meta['sha256'] or old['ready']!=p['ready'] or len(old['rows'])!=meta['games']:
            raise ValueError('Published ordinary-play snapshot not intact')
        before=len(has); sample=0
        for row in slate(old):
            sample+=1
            if row['key'] in has:continue
            has.add(row['key']);row['source']=n
            for k,v in cols.items():v.append(row[k])
        receipts.append(dict(path=str(q),games=meta['games'],valid_optical_approaches=sample,dedup_added=len(has)-before))
        print(q.parent.name,q.name,meta['games'],sample,len(has)-before,flush=True)
    result={k:np.asarray(v) for k,v in cols.items()}
    ids=np.unique(result['id']); shuffled=np.random.default_rng(p['held_seed']).permutation(ids)
    held=shuffled[:max(24,int(len(ids)*.24))]; train=shuffled[len(held):]
    small=np.random.default_rng(p['small_seed']).permutation(train)[:32]
    temp=BANK.with_name(BANK.name+'.tmp')
    with temp.open('wb') as out:
        np.savez_compressed(out,**result,held_ids=np.sort(held),small_ids=np.sort(small),plan=_hash(PLAN))
    temp.replace(BANK)
    _write(NOTE,dict(plan=_hash(PLAN),cache=_hash(BANK),receipt=receipts,unique_release_ids=len(ids),
         rows=len(has),actual_paid=int(result['paid'].sum()),actual_missed=int((~result['paid']).sum()),
         held_release_ids=held.tolist(),small_release_ids=small.tolist(),cpu_s=process_time()-started))
    print('observed',len(has),'paid',result['paid'].sum(),'distinct release IDs',len(ids),flush=True)


def execution(flat,h):
    """Reconstruct a smooth-enough signed-rate-feasible candidate, not a source tape."""
    k=np.vstack([np.zeros(5),np.asarray(flat).reshape(len(KNOTS)-1,5)])
    raw=np.stack([np.interp(np.arange(1,h+1)/h,KNOTS,k[:,j]) for j in range(5)],axis=1)
    q=np.zeros(5); out=[]
    for r in raw:
        q=q+np.clip(r-q,-.8*STRIDE,.8*STRIDE)
        out.append(q.copy())
    return np.stack(out)


class Library:
    def __init__(self,X,Y,paid):
        self.X=np.ascontiguousarray(X); self.Y=np.ascontiguousarray(Y);self.paid=np.asarray(paid,bool)
        self.tree=cKDTree(self.X)
        pp=self.Y[:,::].std(0)
        self.output_scale=np.maximum(.07,pp)

    def peers(self,f,k=60):
        dist,i=self.tree.query(f,k=min(k,len(self.X)))
        return np.asarray(dist),np.asarray(i)

    def propose(self,f,mode):
        d,i=self.peers(f)
        if mode=='nearest':
            # Closest real paid paths, not averaged. Keep balanced width.
            j=i[self.paid[i]][:3]
            if len(j)<3:j=i[:3]
            return self.Y[j],float(d[0])
        evidence=self.paid[i]; R=self.X[i]-f;Y=self.Y[i]
        w=np.exp(-.5*(d/max(.74,d[min(len(d)-1,23)]))**2)
        if mode!='blind':w=w*np.where(evidence,1.,.045)
        z=Y/self.output_scale
        # Deterministic but distinct modes in action shape, not just three
        # copies of the first retrieved fixed motion.
        chosen=[int(np.argmax(w))]; trace=np.full(len(z),np.inf)
        for _ in range(2):
            trace=np.minimum(trace,np.mean((z-z[chosen[-1]])**2,axis=1));
            chosen.append(int(np.argmax(w*trace)))
        anchors=z[chosen]; key=np.zeros(len(z),dtype=int)
        for _ in range(3):
            key=((z[:,None]-anchors[None,:])**2).mean(-1).argmin(1)
            for j in range(3):
                use=key==j
                if np.count_nonzero(use):anchors[j]=(w[use]@z[use])/w[use].sum()
        out=[]
        for j in range(3):
            take=(key==j)
            if take.sum()<3:
                order=np.argsort(np.mean((z-anchors[j])**2,axis=1))[:max(5,int(take.sum()))]
                take[order]=True
            U=np.c_[np.ones(take.sum()),R[take]]; wc=w[take]
            reg=np.eye(U.shape[1])*.77;reg[0,0]=.025
            v=np.linalg.solve(U.T@(wc[:,None]*U)+reg,U.T@(wc[:,None]*Y[take]))[0]
            v=np.clip(v,np.min(Y[take],axis=0)-.022,np.max(Y[take],axis=0)+.022)
            mass=float(wc.sum())
            out.append((v,mass))
        out.sort(key=lambda a:-a[1]); return np.stack([p[0] for p in out]),float(d[0])


def ci(delta,ids):
    agg=np.array([np.mean(delta[ids==z]) for z in np.unique(ids)])
    if not len(agg):return dict(n=0,mean=None,interval=[None,None])
    rng=np.random.default_rng(17349107)
    sim=agg[rng.integers(len(agg),size=(8000,len(agg)))].mean(1)
    return dict(n=len(agg),mean=float(agg.mean()),interval=np.quantile(sim,[.025,.975]).tolist())


def offline():
    p=_read(PLAN); held_info=_read(NOTE)
    if _hash(BANK)!=held_info['cache']:raise ValueError('Prepared corpus changed')
    started=process_time()
    with np.load(BANK) as archive:ar={k:archive[k] for k in archive.files}
    x,y,paid,ids=[ar[k] for k in ('X','Y','paid','id')]; held=np.isin(ids,ar['held_ids']); train=~held
    full=Library(x[train],y[train],paid[train]); early=train & np.isin(ids,ar['small_ids']); small=Library(x[early],y[early],paid[early]); rows=[]
    physical=ar['physical']
    for i in np.flatnonzero(held & paid):
        f=x[i];h=int(ar['h'][i]); valid=int(ar['valid'][i]); nominal=physical[i][:valid]
        alternatives=[]
        for mode in MODES:
            m=small if mode=='small' else full
            generated,support=m.propose(f,mode)
            predicted=np.stack([execution(v,h)[:valid] for v in generated]); error=predicted-nominal
            rms=np.sqrt(np.mean(error**2,axis=(1,2))); rates=np.diff(np.concatenate([np.zeros((len(predicted),1,5)),error],axis=1),axis=1)
            j=int(np.argmin(rms))
            novelty=min(float(np.linalg.norm(z-v)) for z in generated for v in m.Y[m.peers(f,k=60)[1]])
            alternatives.append(dict(mode=mode,rms=float(rms[j]),first5_rate_rms=float(np.sqrt(np.mean(rates[j,:5]**2))/STRIDE),
                               novel_offset_norm=float(novelty),support=float(support),proposals=len(generated)))
        lane,height=ar['arc'][i];rows.append(dict(i=int(i),id=int(ids[i]),hard_wing=bool(.09<=abs(lane)<=.38 and .947<=height<=1.065),
                                           public_projected_x=float(lane),public_projected_z=float(height),alternatives=alternatives))
    results={}
    for label,book in (('all_paid',rows),('observed_hard_wing',[r for r in rows if r['hard_wing']])):
        error=np.asarray([[q['rms'] for q in r['alternatives']] for r in book]); groups=np.array([r['id'] for r in book]);
        if not len(book):continue
        results[label]=dict(n=len(book),release_groups=len(set(groups)),rms_median_rad=dict(zip(MODES,np.median(error,axis=0).tolist(),strict=True)),
            normalized_first5_rate_rms_median=dict(zip(MODES,np.median([[q['first5_rate_rms'] for q in r['alternatives']] for r in book],axis=0).tolist(),strict=True)),
            learned_advantage={k:ci(error[:,i]-error[:,-1],groups) for i,k in enumerate(MODES[:-1])})
    g=p['gate']; hard=results.get('observed_hard_wing'); qualified=bool(hard and hard['n']>=g['minimum_hard_paid'] and
            hard['release_groups']>=g['minimum_release_groups'] and hard['rms_median_rad']['paid'] <=
            (1-g['relative_hard_rms_improvement_over_nearest'])*hard['rms_median_rad']['nearest'] and
            hard['learned_advantage']['blind']['interval'][0]>0 and hard['learned_advantage']['small']['mean']>0)
    _write(REPORT,dict(plan=_hash(PLAN),corpus=_hash(BANK),groups=results,advance=qualified,rows=rows,
        trained_contexts=int(train.sum()),small_count=int(early.sum()),held_contexts=int(held.sum()),cpu_s=process_time()-started))
    print(results,'advance',qualified,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('plan','collect','offline'))
    {'plan':register,'collect':collect,'offline':offline}[p.parse_args().stage]()
