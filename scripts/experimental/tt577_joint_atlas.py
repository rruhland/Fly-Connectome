"""Learn a source-balanced atlas of actually issued coordinated joint feedback."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from time import process_time

import numpy as np

from . import tt577_archive as A
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

ROOT = A.ROOT
FIT = ROOT / 'atlas-fit-protocol.json'
MODEL = ROOT / 'direct-atlas.npz'
REPORT = ROOT / 'release-held-issued.json'
SEED = 5771403
MODES = 4
WIDTH = 96
FOLDS = 4
# Fixed scales are typical regulation observations and signed actuator units, not launch metadata.
XC = np.array([0., -1.00, .96, 0., -3.8, 0.])
XS = np.array([.23, .55, .18, 1.7, 1.3, 2.6])
READY = np.array([-.0187395, -1.7453293, -1.69, 1.5873654, -.7202939])
EDGE = -.50
BOUND = .30
BLEND = .55
FAMILY = (*A.SOURCES, 'repairs')
PRIOR_WEIGHT = np.array([.21, .12, .31, .16, .20])


def feature(x, q, ref, prev):
    q = np.asarray(q)[:5]
    p = np.asarray(prev)[:5] if prev is not None else q
    return np.clip(np.r_[((np.asarray(x)-XC)/XS), (q-READY)/.48, (q-p)/.048,
                         (np.asarray(ref)[:5]-q)/.20], -4, 4)


def oncue(x):
    return x is not None and x[4] < -.9 and -1.51 < x[1] < EDGE and .73 < x[2] < 1.20


def active(x):
    return x is not None and x[4] < -.9 and -1.67 < x[1] < EDGE


def section(x):
    # Segments only label the direction traveled by actually issued feedback during fitting.
    return 0 if x[1] > -.83 else 1 if x[1] > -1.18 else 2


def protocol():
    p = _read(A.MANIFEST)
    registered = dict(schema='tt577-source-balanced-receipt-chart-feedback',
                      pins={str(f): _hash(f) for f in (Path(__file__), Path(A.__file__), A.MANIFEST)},
                      using='Every deduplicated dense source of TT577; actual bounded signed controls, not a '
                            'teacher/reference/target label. One per-receipt coherent program signature in '
                            'three observed ball-depth bands. Archive paid segments and separately better '
                            'physically compared interventions; no exact contacted position is an actor input.',
                      calibration='Four folds leave complete starting release groups out across all sources; '
                                  'matched branch shares its earliest dense base group whenever available, '
                                  'regardless of changed physical suffix. An eligible current line has both '
                                  'successful movement source support and a nearby actual beneficial trial. '
                                  'No outcome predicted on an unissued suggested move is a positive label.',
                      runtime='One chart chosen from first observed inward camera/encoder/reference packet. '
                              'Later active commands are bounded partial replacements, each computed from own '
                              'current optics, q, preceding measured q, and ref. Approach before selection, '
                              'lost sight, unsupported context, and outward recovery are exact TT553. No '
                              'teacher, native geometry, detector state, future path or ball target is input.',
                      seed=SEED, phases=3, modes=MODES, width_per_mode=WIDTH, folds=FOLDS,
                      reserve_motor_prior_weights=PRIOR_WEIGHT.tolist(),
                      exact_archive=_hash(A.MANIFEST), true_better_count=sum(
                          q['useful_corrections'] for q in p['corrections'].values()))
    if FIT.exists():
        if _read(FIT) != registered:
            raise ValueError('Changed sealed direct motor fit')
    else:
        _write(FIT, registered)
    return registered


def dense_rows():
    groups = {}
    source_sets = defaultdict(set)
    ds = []
    for a, _, g, i, shot, r, obs in A.unique_records():
        groups[i] = g
        source_sets[a].add(g)
        for leg in r['placements']['delivered']:
            if not leg['near_landed'] or leg['near_contact'] is None or leg['far_contact'] is None:
                continue
            base = r['actions']
            end = A.late_indices(leg).stop
            # Native ownership scopes which observed packet receives the factual paid label.
            # The cue itself is found only with oncue(), identically to deployed logic.
            lo = int(np.ceil(leg['far_contact']['time']*60.-1.e-7))
            seq = [t for t in range(max(lo, 1), end) if oncue(obs[t]['x'])]
            if not seq:
                continue
            s = seq[0]
            js = [t for t in range(s, end) if active(obs[t]['x'])]
            if not js:
                continue
            P = [feature(obs[t]['x'], obs[t]['q'], obs[t]['ref'], obs[t-1]['q']) for t in js]
            D = [section(obs[t]['x']) for t in js]
            ds.append(dict(family=a, group=g, release=i, leg=leg.get('leg', -1),
                           seq=np.asarray(P), depth=np.asarray(D), goal=np.asarray(base)[js, :5],
                           cue=P[0], actual_changed=None))
    return ds, groups, source_sets


def read_correction_bank(groups):
    matched = []
    corrections = []
    for family, _, tape, gain, effort, _ in A.correction_records():
        g = groups.get(tape['card']['id'], tape['card']['id'])
        cut = tape['cut']
        # This cue was really attained on the actual unmodified prior prefix.
        first = feature(cut['x'], cut['q'], cut['ref'], None)
        seq0 = [p for p in tape['public_issued'] if oncue(p['x'])]
        seq = [p for p in tape['public_issued'] if active(p['x'])]
        if not seq:
            continue
        K=[];Y=[];base=[];depth=[];last=seq[0]
        for a in seq:
            delta = a['q'] if a['t'] - last['t'] != 1 else last['q']
            K.append(feature(a['x'], a['q'], a['ref'], delta))
            Y.append(a['issued'][:5])
            base.append(a['base'][:5])
            depth.append(section(a['x']))
            last=a
        row=dict(family='repairs', group=g, release=tape['card']['id'], leg=tape.get('leg', -1),
                 origin=family, seq=np.asarray(K), goal=np.asarray(Y), depth=np.asarray(depth),
                 cue=first, factual_gain=gain, baseline=np.asarray(base))
        row['actual_changed'] = sum(np.max(np.abs(row['goal']-row['baseline']),axis=1)>=.025)
        # Nonbeneficial cases retain the exact default head. We never turn an action
        # that was not issued on this body into a synthetic time-series target.
        matched.append(row)
        if gain > 0 and row['actual_changed']:
            corrections.append(row)
    return matched, corrections


def assign_folds(groups, data):
    links={}
    for a in A.SOURCES:
        q=sorted({r['group'] for r in data if r['family']==a},
                 key=lambda g:digest_json([SEED,'fold',a,g]))
        phase = {'mentor':0,'ordinary':1,'rollin':3,'assisted':2}[a]
        for i,g in enumerate(q):
            links.setdefault(g,(i+phase)%FOLDS)
    for r in data:
        g=r['group']
        links.setdefault(g,int(digest_json([SEED,g])[:8],16)%FOLDS)
    return links


def receipt_weights(episodes):
    gs = defaultdict(set)
    den = Counter()
    for r in episodes:
        gs[r['family']].add(r['group']);den[(r['family'], r['group'])]+=1
    w = np.array([PRIOR_WEIGHT[FAMILY.index(r['family'])]/len(gs[r['family']])/
                  den[(r['family'],r['group'])] for r in episodes])
    return w/w.sum()


def pack(episodes, w):
    x=np.concatenate([q['seq']for q in episodes])
    y=np.concatenate([q['goal']for q in episodes])
    m=np.concatenate([np.full(len(q['seq']), k)for k,q in enumerate(episodes)])
    k=np.vstack([q['cue']for q in episodes])
    s=np.concatenate([np.full(len(q['seq']), w[j]/len(q['seq']))for j,q in enumerate(episodes)])
    return x,y,m,k,s


def features(x, projection, offset):
    x=np.atleast_2d(x)
    return np.c_[np.ones(len(x)),x,np.tanh(x@projection+offset)]


def ridge(x,y,w,strength):
    z=x.T@(x*w[:,None]);z.flat[::len(z)+1]+=strength
    return np.linalg.solve(z,x.T@(y*w[:,None]))


def signature(episodes, error):
    q=[];cur=0
    for e in episodes:
        n=len(e['seq']);d=e['depth'];er=error[cur:cur+n];cur+=n
        avg=er.mean(axis=0)
        q.append(np.concatenate([er[d==k].mean(axis=0)if np.any(d==k)else avg for k in range(3)]))
    return np.array(q)


def cluster(z,w):
    # Deterministic weighted unique shot signatures, never one label per correlated control tick.
    scale=np.maximum(.16,np.sqrt(np.average((z-np.average(z,axis=0,weights=w))**2,axis=0,weights=w)))
    z=z/scale
    center=[z[np.argmax(w*np.sum(z*z,axis=1))]]
    for _ in range(MODES-1):
        d=np.min(np.sum((z[:,None]-np.asarray(center))**2,axis=2),axis=1)
        center.append(z[np.argmax(d*np.log1p(w/w.min()))])
    center=np.array(center)
    for _ in range(24):
        d=np.argmin(np.sum((z[:,None]-center)**2,axis=2),axis=1)
        c=np.vstack([np.average(z[d==k],axis=0,weights=w[d==k])if np.any(d==k)else center[k]
                     for k in range(MODES)])
        if np.max(np.abs(c-center))<1.e-6:
            break
        center=c
    return d


def calibrate(matched, style, x, w, projection, offset):
    centers=np.vstack([q['cue']for q in matched])
    g=np.asarray([q['factual_gain']>0 and q['actual_changed'] for q in matched],bool)
    if not (g.sum()>=3 and (~g).sum()>=3):
        raise ValueError('Both actual action support and withheld support are needed')
    # Fixed radius scale from how unrelated favorable practice releases lie in public state space.
    # Isolated labeled positives are not a license to extrapolate a different movement.
    A0=centers[g]
    d=np.sqrt(np.mean((A0[:,None,:]-A0[None,:,:])**2,axis=2))
    np.fill_diagonal(d,np.inf)
    rad=float(np.quantile(np.min(d,axis=1),.75))
    src=np.asarray([q['group']for q in matched])
    return dict(support=centers,support_positive=g,support_scale=np.asarray(rad),support_groups=src)


def learn(episodes, matched):
    w=receipt_weights(episodes);X,Y,owner,Q,m=pack(episodes,w)
    rng=np.random.default_rng(SEED)
    P=rng.normal(size=(X.shape[1],WIDTH*MODES))/np.sqrt(X.shape[1])*.9
    B=rng.uniform(-.8,.8,WIDTH*MODES)
    F=features(X,P,B)
    small=F[:,:X.shape[1]+1+WIDTH]
    Ws=ridge(small,Y,m,.0025)
    C=cluster(signature(episodes,Y-small@Ws),w)
    Yclass=np.eye(MODES)[C]
    r=ridge(features(Q,P[:,:WIDTH],B[:WIDTH]),Yclass,w,.0075)
    charts=[]
    for k in range(MODES):
        i=C[owner]==k
        if not np.any(i):
            raise ValueError('Registered coordinated class had no receipt')
        # A sparse mode only learns difference around shared whole-source current feedback.
        correction=ridge(small[i],Y[i]-small[i]@Ws,m[i]/sum(m[i]),.004)
        charts.append(Ws+correction)
    # Equal total nonlinear capacity, identical receipt weighting, same actual output labels.
    global_map=ridge(F,Y,m,.0035)
    return dict(projection=P,offset=B,global_map=global_map,charts=np.array(charts),route=r,
                counts=np.bincount(C,minlength=MODES),
                source_mode_counts=np.array([np.bincount(C[[a['family']==f for a in episodes]],
                                         minlength=MODES)for f in FAMILY]),
                **calibrate(matched,C,X,m,P,B))


def route(cue,m):
    t=features(cue,m['projection'][:,:WIDTH],m['offset'][:WIDTH])@m['route']
    order=np.argsort(t[0])
    return int(order[-1]),float(t[0,order[-1]]-t[0,order[-2]])


def in_support(cue,m):
    d=np.sqrt(np.mean((m['support']-cue)**2,axis=1))
    p=m['support_positive'];rad=float(m['support_scale'])
    close=d<=rad*1.40
    # Use group exclusion, not row counts; no gate uses the current or future score.
    groups=np.unique(m['support_groups'][close & p])
    if len(groups)<2:
        return False
    w=np.exp(-.5*(d / max(rad, 1.e-6))**2)*close
    return bool(np.sum(w[p])>np.sum(w[~p])*.55)


def predict(m,q,role,key):
    if role=='atlas':
        return np.clip(features(q,m['projection'][:,:WIDTH],m['offset'][:WIDTH])@m['charts'][key],-.8,.8)
    return np.clip(features(q,m['projection'],m['offset'])@m['global_map'],-.8,.8)


def endpoint_error(r,v):
    e=v-r['goal']
    strong=np.abs(r['goal'])>.2
    return dict(square=float(np.mean(e**2)),
                strong_opposite=int(np.sum((r['goal']*v<0)&strong)),
                strong_count=int(np.sum(strong)),
                late_square=float(np.mean(e[-8:]**2)))


def grouped_errors(rows,key):
    s=defaultdict(list)
    for r in rows:
        s[r['group']].append(r[key])
    valid=[a for a in s.values() if a]
    return dict(group_rmse=float(np.sqrt(np.mean([np.mean([v['square']for v in a])for a in valid]))),
                group_final8_rmse=float(np.sqrt(np.mean([np.mean([v['late_square']for v in a])for a in valid]))),
                strong_wrong_sign=float(sum(v['strong_opposite']for a in valid for v in a)/
                                        max(1,sum(v['strong_count']for a in valid for v in a))))


def fit():
    p=protocol()
    manifest=_read(A.MANIFEST)
    if any(_hash(Path(f)) != h for f,h in manifest['pins'].items()):
        raise ValueError('Actual physical base data changed')
    data,groups,prior=dense_rows();bank,paid=read_correction_bank(groups);data+=paid
    folds=assign_folds(groups,data)
    results=[];evidence=[]
    for k in range(FOLDS):
        fitting=[r for r in data if folds[r['group']]!=k]
        held=[r for r in data if folds[r['group']]==k]
        trainbank=[r for r in bank if folds.get(r['group'],int(digest_json([SEED,r['group']])[:8],16)%FOLDS)!=k]
        W=learn(fitting,trainbank)
        for q in held:
            select, gap=route(q['cue'],W)
            atlas=predict(W,q['seq'],'atlas',select)
            pooled=predict(W,q['seq'],'pooled',select)
            z=dict(family=q['family'],group=q['group'],release=q['release'],n=len(q['seq']),chart=select,margin=gap,
                   supported=in_support(q['cue'],W),atlas=endpoint_error(q,atlas),pooled=endpoint_error(q,pooled))
            if q['family']=='repairs':
                base=q['baseline']
                z['incumbent']=endpoint_error(q,base)
                for tag,predicted in (('atlas',atlas),('pooled',pooled)):
                    diff=predicted-base;actual=q['goal']-base
                    z[tag]['alignment']=float(np.sum(diff*actual)/max(1.e-9,np.linalg.norm(diff)*np.linalg.norm(actual)))
            results.append(z)
        evidence.append(dict(fold=k,train_groups=len({r['group']for r in fitting}),
               held_groups=len({r['group']for r in held}),chart_occupation=W['source_mode_counts'].tolist()))
        print('TT577 fold',k,len(fitting),len(held),W['counts'].tolist(),flush=True)
    summary={}
    for family in FAMILY:
        sample=[r for r in results if r['family']==family]
        summary[family]=dict(groups=len({r['group']for r in sample}),strokes=len(sample),
                rows=sum(r['n']for r in sample),supported=sum(r['supported']for r in sample),
                atlas=grouped_errors(sample,'atlas'),pooled=grouped_errors(sample,'pooled'))
    repair=[r for r in results if r['family']=='repairs']
    summary['repairs']['incumbent_exact_current']=grouped_errors(repair,'incumbent')
    summary['repairs']['advantage_direction']={v:sum(r[v]['alignment']>0 for r in repair)for v in ('atlas','pooled')}
    W=learn(data,bank)
    np.savez_compressed(MODEL,**W)
    _write(REPORT,dict(protocol=_hash(FIT),model=_hash(MODEL),same_signed_targets=True,
                       receipts=results,folds=evidence,summary=summary,
                       retained_negative_labels=sum(r['factual_gain']<=0 for r in bank),
                       support_radius=float(W['support_scale'])))
    print('TT577 whole release held',summary,flush=True)


def load():
    q=_read(REPORT)
    if q['model']!=_hash(MODEL) or q['protocol']!=_hash(FIT):
        raise ValueError('Direct actor and held release audit differ')
    with np.load(MODEL) as f:
        return {k:f[k] for k in f.files}


class Player:
    """One selected closed-loop motor chart. It receives no future frame or referee event."""
    def __init__(self, role, model=None):
        from .tt553_preference_fit import Player as Stock
        from .tt547_signed_innovation import limit_signed
        self.base=Stock('learned')
        self.limits=limit_signed
        self.role=role
        self.model=model
        self.prev=None
        self.state=None
        self.armed=True
        self.tick=0
        self.windows=[]
        self.extra_cpu=0.
        self.changed=0

    @property
    def onsets(self):return self.base.onsets
    @property
    def fallback(self):return self.base.fallback
    @property
    def cpu(self):return self.base.cpu+self.extra_cpu

    def command(self,x,q,ref,stride,lo,hi):
        nominal=self.base.command(x,q,ref,stride,lo,hi)
        if self.role=='tt553':
            return nominal
        t=process_time()
        if x is not None and x[4]>.85:
            self.state=None;self.armed=True
        now=None if x is None else feature(x,q,ref,self.prev)
        if self.armed and oncue(x):
            # The cue's difference is causal and derives from actual public own encoder movement.
            cue=now.copy()
            self.armed=False
            mode,conf=route(cue,self.model)
            ok=in_support(cue,self.model)
            self.state=mode if ok else None
            self.windows.append(dict(t=self.tick,mode=self.state,supported=ok,gap=conf,cue=cue.tolist()))
        sent=nominal
        if self.state is not None and active(x):
            u=predict(self.model,now,self.role,self.state)[0]
            deviation=np.clip(BLEND*(u-nominal[:5]),-BOUND,BOUND)
            sent=nominal.copy()
            sent[:5]=self.limits(nominal[:5]+deviation,ref[:5],stride[:5],lo[:5],hi[:5])
            self.changed+=int(np.max(np.abs(nominal-sent))>=.025)
        self.prev=np.array(q);self.tick+=1
        self.extra_cpu+=process_time()-t
        return sent


if __name__=='__main__':
    a=ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=('seal','fit'))
    q=a.parse_args()
    (protocol if q.stage=='seal' else fit)()
