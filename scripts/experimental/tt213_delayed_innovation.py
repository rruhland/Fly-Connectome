"""Learn ordinary stereo's next observed positions from causal delayed innovations.

No physics step, learned interception goal, reward, or evaluator state enters a fit.
"""
import argparse
from collections import deque
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .tt4_transfer_trial import _hash, _read, _write
from .tt37_rebound import ReboundReadout
from .tt29_vision import BOUNCE_Z

ROOT=Path('artifacts/tt213_delayed_innovation')
PLAN=ROOT/'protocol.json'
OUT=ROOT/'forecast.json.gz'
RESULT=ROOT/'results.json'
LEGACY=Path('artifacts/tt37/rebound.npz')
OLD=Path('artifacts/tt126_far_reversal')
CLOCK=OLD/'clock.json.gz'
TRAIN=Path('artifacts/tt37/visual-observations-development.npz')
CHECK=Path('artifacts/tt37/visual-observations-held.npz')
CONFLICT=(15077,9118,11691,9336)
DT=1./30.
H=np.asarray([DT,2*DT,3*DT])
GRAV=np.array([0.,0.,-9.81])
PATCH=np.array([.25,.95,.20,.85,2.75,1.6,.65,.90,1.25,.65,.90,1.25,
                .023,.035,.027,1.,1.])
EARLY=2*DT
LATE=5*DT
K=24
TAU=.85


def seal():
    p=_read(OLD/'protocol.json')
    existing={name:[p['source_ids'][a] for a in p[name]] for name in ('development','held')}
    def ids(p):
        with np.load(p) as d:return sorted(set(map(int,d['groups'][:,0])))
    dev=ids(TRAIN);test=ids(CHECK)
    train=sorted((set(dev)|set(existing['development']))-set(CONFLICT))
    test=sorted(set(test)-set(train)-set(CONFLICT))
    clock=sorted(set(existing['held'])-set(train)-set(test)-set(CONFLICT))
    if set(train)&set(test) or set(train)&set(clock) or len(clock)!=17:
        raise ValueError('Changed fixed release-disjoint calibration boundary')
    q=dict(schema='tt213-ordinary-observation-space-innovation-v1',
           references={str(f):_hash(f) for f in (LEGACY,CLOCK,OLD/'protocol.json',TRAIN,CHECK)},
           training=train,tt37_full_trace_hold=test,exact_legacy_hold=clock,excluded=list(CONFLICT),
           horizons_s=H.tolist(),feature_scales=PATCH.tolist(),
           inputs='Whole stock-30Hz public metric stereo histories, including missing frames and all observed legal/fault '
                  'episodes. Fixed raw optical prior, last local secants, and one already known previous innovation. '
                  'Fit the vector error in actual next measured positions directly rather than deriving a selected '
                  'future smooth slope, assigning a bounce time to the learner, fitting contact parameters, or choosing '
                  'between camera variants. No current or future native state, events, scores, or test release identity '
                  'are presented to the forecaster. Encoders/commands and native truth on TT126 are audit inputs only.',
           memory='Frozen cKDTree using release-disjoint chronological delayed public labels. Online adds a bounded '
                  'memory only when the future raw observation has become past/current, zero reset at each independent '
                  'sequence. All valid later measurements are potential updates, not just legal contacts.',
           gate='On exact stock-camera held traces with an actual near table bounce, the 0–66.7ms postbounce window '
                'must reduce 66.7ms vertical error and current-implied deep z absolute error by >=20% over unchanged '
                'stock plus common bounce propagation, beat the plain raw state baseline rather than merely replacing '
                'it, improve the vertical held mean on five distinct releases, and preserve late settled error '
                'within +2mm. Also require supporting delayed public RGB improvement on at least three independent '
                'complete-TT37 held releases, >=80% coverage relative to stock on actionable native windows, and '
                'no material worsening against the audit-only true position metric. Assess earlier descent, missing '
                'cues, and all outcomes separately. Positive optics are only permission to design a later physical gate.')
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists() and _read(PLAN)!=q:raise ValueError('Changed held design')
    if not PLAN.exists():_write(PLAN,q)
    return q


def safe(x, size):
    a=np.asarray(x,dtype=float) if x is not None else np.full(size,np.nan)
    return a if a.shape==(size,) and np.isfinite(a).all() else None


def read_clock(ids, assess=True):
    d=_read(CLOCK)
    if not d['complete'] or not all(x['exact'] for x in d['rows']):
        raise ValueError('Incomplete original native stereo capture')
    out=[]
    for r in d['rows']:
        if r['id'] not in ids:continue
        bounces=[v for v in r['events'] if v['kind']=='legal_return' and v.get('side')==-1] if assess else []
        frames=[]
        past=[]
        for y in r['frames']:
            if not y['exposure']:continue
            now=y['t']/60.
            p=safe(y['raw'],3);q=safe(y['standard'],6)
            frames.append(dict(t=now,raw=p,old=q))
            if not assess:continue
            index=sum(v['time']<=now+1e-9 for v in bounces)
            difference=next((now-v['time'] for v in bounces if -3*DT<now-v['time']<=LATE+.002),None)
            prior_far=next((v for v in reversed(r['events']) if v['kind']=='contact' and
                            v['time']<=now+1e-9),None)
            near=next((v for v in r['events'] if v['kind']=='contact' and v['side']==1 and v['time']>=now),None)
            true=np.asarray(y['truth'])
            window=None
            if prior_far and prior_far['side']==-1 and difference is not None and -.49>true[1]>-1.36:
                window='descent' if difference<0 else 'early' if difference<=EARLY else 'late'
            past.append(dict(truth=true,inbound=bool(prior_far and prior_far['side']==-1),
                             phase=window,from_bounce=difference,leg=index,
                             before_near_safe=near is None or near['time']>=now+.075,
                             encounter=None if near is None else near['time']))
        out.append(dict(release=r['id'],key=('clock',r['game']),frames=frames,evaluation=past if assess else None))
    return out


def read_tt37(path,ids,assess=False):
    with np.load(path) as f:
        s,g=f['sensor'].copy(),f['groups'].copy()
        truth=f['evaluation'].copy() if assess else None
    turns=np.r_[0,np.flatnonzero(np.any(g[1:]!=g[:-1],axis=1))+1,len(g)]
    out=[]
    for lo,hi in zip(turns,turns[1:],strict=False):
        key=tuple(map(int,g[lo]));j=key[0]
        if j not in ids:continue
        ext=ReboundReadout(LEGACY) if assess else None
        frames=[];evals=[]
        if assess:
            native=truth[lo:hi]
            near=(native[:,9]==-1)&(native[:,10]>.5)
            table=s[lo:hi][near&~np.r_[False,near[:-1]],0]
        for i,z in enumerate(s[lo:hi]):
            now=float(z[0]);p=safe(z[1:4],3)
            old=safe(z[4:10],6) if assess and 0<=z[10]<=.070 else None
            if ext is not None:
                old_out=ext.update(now,p,old)
                if old_out is not None:old=np.asarray(old_out)
                if old is not None and abs(old[4])<.9:old=None
            frames.append(dict(t=now,raw=p,old=old))
            if assess:
                v=native[i,:6]
                diff=next((now-t for t in table if -3*DT<now-t<=LATE+.001),None)
                recent=native[i,9]==-1
                ph=None
                if recent and diff is not None and -.49>v[1]>-1.36:
                    ph='descent' if diff<0 else 'early' if diff<=EARLY+1e-8 else 'late'
                nxt=np.flatnonzero(native[i:,9]==1)
                safe_=not len(nxt) or bool(s[lo+i+nxt[0],0]>now+.075)
                evals.append(dict(truth=v,inbound=bool(recent),phase=ph,from_bounce=diff,
                                  leg=int(sum(table<=now)),before_near_safe=safe_))
        out.append(dict(release=j,key=('tt37',*key),frames=frames,evaluation=evals if assess else None))
    return out


def acceleration(v):
    return GRAV-.13*np.linalg.norm(v,axis=-1,keepdims=True)*v


def transport(v):
    """Small known-geometry carrier, shared by the exact stock and raw forecasts."""
    v=np.asarray(v);p=v[:3].copy();u=v[3:].copy();out=[]
    # 4 substeps per public exposure and at most one unobserved near bounce.
    bounced=False;nsub=4;dt=DT/nsub
    for j in range(3*nsub):
        a=acceleration(u)
        q=p+dt*(u+.5*a*dt)
        if not bounced and p[2]>=BOUNCE_Z>q[2] and u[2]<0 and abs(q[0])<.76 and abs(q[1])<1.37:
            f=float(np.clip((p[2]-BOUNCE_Z)/max(1.e-12,p[2]-q[2]),0.,1.))
            left=dt*(1-f);next_v=(u+dt*f*a)*[.978,.978,-.83]
            p=p+f*(q-p);p[2]=BOUNCE_Z
            anew=acceleration(next_v)
            p=p+left*(next_v+.5*left*anew);u=next_v+left*anew
            bounced=True
        else:p=q;u+=dt*a
        if (j+1)%nsub==0:out.append(p.copy())
    return np.stack(out)


def causal_features(frames):
    """Yield public encoder-independent object summaries in strict exposure order."""
    points=deque(maxlen=5);previous=None;rows=[]
    for y in frames:
        now=y['t'];raw=y['raw']
        innovation=np.zeros(3)
        if raw is not None and previous is not None and abs(now-previous[0]-DT)<1.e-6:
            innovation=np.clip(raw-previous[1],-.17,.17)
        if raw is not None:points.append((now,raw))
        x=base=None
        if raw is not None and len(points)>=3 and now-points[-3][0]<=4*DT+1.e-7:
            diffs=np.diff([p[0] for p in points])
            recent=np.diff(np.asarray([r[1] for r in points]),axis=0)/diffs[:,None]
            v=recent[-1]+.5*diffs[-1]*acceleration(recent[-1])
            if np.linalg.norm(v)<16 and .64<raw[2]<2.20:
                d1=(recent[-1]-recent[-2]).clip(-8.,8.)
                d2=(recent[-2]-recent[-3]).clip(-8.,8.) if len(recent)>2 else np.zeros(3)
                x=np.r_[raw-[0.,0.,BOUNCE_Z],v,d1,d2,innovation,
                        diffs[-1]/DT-1.,float(previous is not None)]/PATCH
                state=np.r_[raw,v]
                base=transport(state)
                previous=(now,base[0])
            else:state=None
        else:state=None
        rows.append(dict(t=now,raw=raw,x=x,base=base,state=state,old=y['old']))
    return rows


def supervise(rows):
    """Only returns samples whose future target has really arrived."""
    samples=[[] for _ in H];clock={round(y['t']/DT):y for y in rows}
    for now,y in clock.items():
        if y['x'] is None:continue
        for j in range(len(H)):
            later=clock.get(now+j+1)
            if later is not None and later['raw'] is not None:
                target=np.clip(later['raw']-y['base'][j],-.22,.22)
                samples[j].append((y['x'],target))
    return samples


class Analog:
    def __init__(self,samples):
        self.frozen=[(cKDTree(np.asarray([v[0] for v in sample])),np.asarray([v[1] for v in sample]))
                     for sample in samples]
        self.reset()

    def reset(self):
        self.memory=[deque(maxlen=192) for _ in H]
        self.pending={}
        self.updates=0

    def new(self,row):
        now=round(row['t']/DT);raw=row['raw']
        if raw is not None:
            for j in range(len(H)):
                older=self.pending.get(now-j-1)
                if older is not None:
                    self.memory[j].append((older['x'],np.clip(raw-older['base'][j],-.22,.22)))
                    self.updates+=1
        self.pending={k:v for k,v in self.pending.items() if now-k<len(H)}
        if row['x'] is not None:self.pending[now]=row

    def residual(self,row,online):
        x=row['x'];out=[]
        for j,(tree,y) in enumerate(self.frozen):
            dst,ix=tree.query(x,k=min(K,len(y)))
            obs=y[ix]
            w=np.exp(-.5*(np.asarray(dst)/TAU)**2)
            if online and self.memory[j]:
                M=np.asarray([v[0] for v in self.memory[j]])
                nearest=np.linalg.norm(M-x,axis=1).argsort()[:min(6,len(M))]
                wr=np.exp(-.5*(np.linalg.norm(M[nearest]-x,axis=1)/TAU)**2)
                obs=np.concatenate([obs,np.asarray([self.memory[j][k][1] for k in nearest])])
                w=np.r_[w,wr]
            # Shrink to the unlearned carrier when no nearby history supports a change.
            out.append(w@obs/(w.sum()+1.0))
        return np.asarray(out)


def project(x):
    if x is None or x[4]>-.9 or x[1]<-1.53:return None
    t=(-1.53-x[1])/(.98*x[4])
    if not 0<=t<=.52:return None
    return float(x[2]+t*x[5]-4.905*t*t)


def measure(model,tape):
    data=causal_features(tape['frames'])
    model.reset()
    clock={round(r['t']/DT):(j,r) for j,r in enumerate(data)}
    ans=[]
    for i,r in enumerate(data):
        public_y=r['t'];actual=tape['evaluation'][i]
        model.new(r)
        # Prediction precedes exposure to any evaluator/target. All arms are explicitly causal histories.
        h=round(public_y/DT)
        branches={'stock':(None if r['old'] is None else transport(r['old']),r['old'])}
        if r['x'] is not None:
            branches['raw']=r['base'],r['state']
            for name,z in [('frozen',model.residual(r,False)),('online',model.residual(r,True))]:
                update=(H @ z)/(H @ H)
                state=np.r_[r['state'][:3],r['state'][3:]+np.clip(update,-3.,3.)]
                branches[name]=r['base']+z,state
        if actual['phase'] is None and not actual['inbound']:continue
        # Native contact annotations partition/exclude cross-strike *evaluation* targets only.
        # No such partition is used by training/history/prediction.
        targets=[]
        for j in range(3):
            dest=clock.get(h+j+1)
            if dest is None:targets.append(None);continue
            ix,f=dest;eval_future=tape['evaluation'][ix]
            targets.append((f['raw'],eval_future['truth'][:3]) if eval_future['inbound'] else None)
        cols={}
        for k,(window,state) in branches.items():
            if state is None or window is None:continue
            optical=[];exact=[]
            for z,loc in zip(window,targets,strict=True):
                optical.append(None if loc is None or loc[0] is None else (z-loc[0]).tolist())
                exact.append(None if loc is None else (z-loc[1]).tolist())
            tp=project(actual['truth']);zp=project(state)
            cols[k]=dict(rgb=optical,truth=exact,vel=float(np.linalg.norm(state[3:]-actual['truth'][3:])),
                         deep=None if tp is None or zp is None else zp-tp)
        ans.append(dict(t=public_y,phase=actual['phase'],leg=actual['leg'],from_bounce=actual['from_bounce'],
                        safe=actual['before_near_safe'],truth_y=float(actual['truth'][1]),methods=cols))
    return dict(release=tape['release'],key=tape['key'],updates=model.updates,rows=ans)


def paired_scores(tapes,phase,metric,step,arms=('stock','raw','frozen','online'),component=2):
    releases={};coverage={k:0 for k in arms};all_count=0
    for case in tapes:
        points=[r for r in case['rows'] if r['phase']==phase and r['safe']]
        all_count+=len(points)
        for row in points:
            entries={}
            for a in arms:
                f=row['methods'].get(a)
                if f is None:continue
                error=f[metric] if step is None else f[metric][step]
                if error is None:continue
                v=np.asarray(error)
                val=float(abs(v)) if v.shape==() else (float(np.linalg.norm(v)) if component is None else abs(float(v[component])))
                entries[a]=val;coverage[a]+=1
            if len(entries)==len(arms):
                g=releases.setdefault(case['release'],[])
                g.append(entries)
    curves={str(k):{a:float(np.mean([c[a] for c in seq])) for a in arms}
          for k,seq in releases.items()}
    return dict(count=all_count,coverage=coverage,paired=sum(len(x) for x in releases.values()),
                releases=curves,equal_release={a:float(np.mean([row[a] for row in curves.values()]))
                        for a in arms} if curves else None)


def run():
    p=seal()
    train=read_tt37(TRAIN,p['training'])+read_clock(set(p['training']),False)
    test={'exact':read_clock(set(p['exact_legacy_hold'])),'full':read_tt37(CHECK,p['tt37_full_trace_hold'],True)}
    bank=[[] for _ in H]
    for g in train:
        for b,s in zip(bank,supervise(causal_features(g['frames'])),strict=True):b.extend(s)
    model=Analog(bank)
    checks={name:[measure(model,case) for case in ds] for name,ds in test.items()}
    keys=('descent','early','late')
    measures={}
    for name,tapes in checks.items():
        blocks={}
        for phase in keys:
            blocks[phase]={**{f'{m}{j+1}_{label}':paired_scores(tapes,phase,m,j,component=comp)
                                for m in ('rgb','truth') for j in range(3) for label,comp in (('z',2),('xyz',None))},
                            'deep':paired_scores(tapes,phase,'deep',None),
                            'velocity':paired_scores(tapes,phase,'vel',None)}
        measures[name]=blocks
    v=measures['exact'];u=measures['full']
    e=v['early']['rgb2_z'];late=v['late']['rgb2_z'];proj=v['early']['deep'];truth=v['early']['truth2_z']
    full=u['early']['rgb2_z']
    if all(x['equal_release'] for x in [e,late,proj,truth,full]):
        e1,l1,p1,t1,f1=[x['equal_release'] for x in [e,late,proj,truth,full]]
        winners=sum(a['online']<a['stock'] for a in e['releases'].values())
        other=sum(a['online']<a['stock'] for a in full['releases'].values())
        gates=dict(early_vertical=e1['online']<=.8*e1['stock'] and e1['online']<e1['raw'],
            deep_height=p1['online']<=.8*p1['stock'] and p1['online']<p1['raw'],
            protected_late=l1['online']<=l1['stock']+.002,
            enough_near=winners>=5,full_held_confirmation=other>=3 and f1['online']<f1['stock'],
            coverage=e['coverage']['online']>=.8*e['coverage']['stock'],
            physical_accuracy=t1['online']<=t1['stock']+.002)
    else:gates=dict(enough_common_windows=False)
    summary=dict(protocol=_hash(PLAN),training_horizon_sizes=list(map(len,bank)),
                 native_steps=0,held=measures,native_gate=bool(all(gates.values())),criteria=gates)
    _write(OUT,dict(protocol=_hash(PLAN),rows=checks))
    _write(RESULT,dict(summary,forecast_sha256=_hash(OUT)))
    for k in measures:
        for b in keys:
            w=measures[k][b]['rgb2_z'];yy=measures[k][b]['deep']
            print(k,b,w['paired'],w['equal_release'],'deep',yy['equal_release'],flush=True)
    print('native gate',gates,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('seal','run'))
    {'seal':seal,'run':run}[p.parse_args().stage]()
