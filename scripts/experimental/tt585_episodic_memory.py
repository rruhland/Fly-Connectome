"""Retain actually earned baseline motion alongside a fixed learned repair head.

Only public optical/body/action traces and ordinary own scalar outcomes enter
the memory.  The two control laws are not refitted or blended.
"""
from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter
from pathlib import Path
from time import process_time,perf_counter

import numpy as np
from scipy.spatial import cKDTree

from . import tt583_center_whole as old,tt583_local_memory as local,tt573_expanded_course as acquired
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

ROOT=Path('artifacts/tt585_episodic_memory');PLAN=ROOT/'protocol.json';MODEL=ROOT/'episodic.npz';META=ROOT/'memory.json'
FLOOR=np.r_[[.06,.06,.06,.25,.25,.25],np.full(5,.04),np.full(5,.025),np.full(5,.01),np.full(5,.25)]


def feature(cut):
    return np.r_[local.public_state(cut),np.asarray(cut['u'])[:5]]


def head():
    p=_read(old.PLAN);ck=p['model']
    return dict(rows=[dict(id=r['id'],x=np.asarray(r['x']),y=np.asarray(r['y']))for r in ck['models']['center']],
                scale=np.asarray(ck['scale']))


def head_choice(cut,h):return local.course.MODES[local.decide(h['rows'],local.public_state(cut),h['scale'])]


def seal():
    if PLAN.exists():return check()
    p=acquired.check();repair=local.course.check();used=set()
    for c in repair['unrelated']:used.update((c['id'],c.get('parent_id',c['id'])))
    for c in p['old']:
        used.update(pt['card']['id']for pt in _read(Path(c['baseline']))['points'])
    previous=_read(old.whole.PLAN)
    used.update(c['id']for c in previous['deck']['assessment']);used.update(previous['deck']['continuation_ids'])
    other=Path('artifacts/tt584_population_motor/protocol.json')
    q=_read(other)
    for d in q['decks'].values():
        used.update(c['id']for c in d['assessment']);used.update(d['continuation_ids'])
    candidates=[c for c in p['practice']if c['id']not in used and c.get('parent_id',c['id'])not in used]
    if not candidates:raise ValueError('No independent actual prior baseline traces')
    files=[Path(__file__),acquired.PLAN,local.course.PLAN,old.PLAN,old.whole.PLAN,other,
           Path(local.__file__),Path(old.whole.__file__),Path(acquired.T.__file__)]
    out=dict(schema='tt585-actual-rewarded-baseline-episodic-competition-v1',cases=candidates,excluded_ids=sorted(used),
        repair_model=str(old.PLAN),pins={str(f):_hash(f)for f in files},feature_floor=FLOOR.tolist(),
        memory='Dense actual public inward baseline trajectories, including paid and failed receives. '
            'Zero branches may supply current and following baselinereceives. Nonzero branches may '
            'supply ONLY following baselineframes AFTER an observed outward reset AND the current '
            'own official award. Every memorycommand must equal the actually recorded TT553 nominal '
            'command. Never credit the intervention current reward to baseline.',
        boundary='Keep TT553 if nearest actually paid baseline trajectory is at least as close as '
            'nearest actually failed baseline trajectory. Otherwise permit the unchanged TT583center '
            'repair choice. Existing repair support/radius unchanged. Current public x,q,ref-q,dq '
            'and actual proposed TT553command; one fixed trainingIQRscale with declared physicalfloors. '
            'No new margin,radius,gain,temperature or sign sweep. Equal evidence favors baseline. '
            'EpisodeID is provenance only. Distance is nearest trajectory point, without frame-count votes.',
        cheap_gate='Freeze rule before inspection: on already physically measured TT583heldneighbor '
            'and eight whole-parent-held cuts, retain>=2actual paid repairs versus TT553 and incur '
            'zero old-paid losses. These are inspected development evidence, not a new population. '
            'Show exact training-paid coverage separately from novel states and whole-parent omission. '
            'If failed, stop before native rather than tune a threshold. If passed, seal new independent '
            'fullpopulation for stock/repair/arbitration, plus complete heldoldskills and signedproofs.',
        public_credit='Only own official award times and an official ownfault at natural terminal '
            'label baselineepisodes. No native contact, ballspin, future scene, target, seed or source '
            'ID is a feature. Existing earned repair paired labels are left unchanged. Frozen firstexam; '
            'later branchless updates could append only actually issued baselinewindows.',
        separation='Eight TT583whole-parent-held cuts, prior12whole-retention trajectories and all '
            'TT583/TT584reserved newstarts are excluded from memory. Practiced dense paid traces '
            'are not called unseen older skills. Evaluation must measure retention, not infer it '
            'from exact interpolation of stored successes.')
    ROOT.mkdir(exist_ok=True);_write(PLAN,out);return out


def check():
    p=_read(PLAN)
    for f,h in p['pins'].items():
        if _hash(Path(f))!=h:raise ValueError(f'TT585 sealed public memory source changed:{f}')
    return p


def ledger(record):
    # Allowlist ordinary own scalar score events. No contact/placement data is
    # passed to the trajectory labeler.
    awards=[e['time']for e in record['events']if e['kind']=='legal_return'and e['side']==1][1:]
    terminal=next((e for e in record['events']if e['kind']=='point'),None)
    return dict(awards=awards,fault=None if terminal is None or terminal['winner']!=-1 else terminal['time'])


def fit():
    p=check();cpu,wall=process_time(),perf_counter();X=[];Y=[];E=[];parents=[];episodes=[];pins={};skips=Counter()
    for c in p['cases']:
        for k in range(13):
            path=acquired.dest(c,k);r=_read(path);pins[str(path)]=_hash(path)
            if not r['scorable']:skips['unscorable']+=1;continue
            reward=ledger(r);start=r['cut']['t']/60.
            ends=[(t,1)for t in reward['awards']if t>=start-1e-9]
            if reward['fault']is not None and reward['fault']>=start:ends.append((reward['fault'],0))
            ends.sort();times=[t for t,_ in ends]
            if k and(not ends or ends[0][1]!=1):skips['intervention_current_failed']+=1;continue
            outward=not bool(k);parts={};previous=np.asarray(r['cut']['prev'])
            for observed,issued,nominal in zip(r['public_suffix'],r['actual_suffix'],r['command_trace'],strict=True):
                q=np.asarray(observed['q']);x=observed['x'];t=observed['t']/60.
                if x is not None and x[4]>.85:outward=True
                j=bisect_left(times,t-1e-9)
                eligible=(x is not None and x[4]<-.85 and -1.63<x[1]<-.48 and x[2]>.77 and j<len(ends))
                if k:eligible=eligible and outward and t>ends[0][0]+1e-9
                if eligible:
                    if nominal['issued']!=issued or nominal['base']!=issued:
                        raise ValueError('A non-baseline command attempted to enter baseline reward memory')
                    cut=dict(x=x,q=q,ref=observed['ref'],prev=previous,u=issued)
                    parts.setdefault(j,[]).append(feature(cut))
                previous=q
            for j,frames in parts.items():
                if len(frames)<2:skips['single_frame']+=1;continue
                index=len(episodes);label=ends[j][1]
                episodes.append(dict(parent=c.get('parent_id',c['id']),id=c['id'],source=str(path),option=k,
                    scalar_reward=label,award_or_fault_time_s=ends[j][0],frames=len(frames),
                    ownership='baseline_current_or_following'if k==0 else'baseline_following_only'))
                X.extend(frames);Y.extend([label]*len(frames));E.extend([index]*len(frames));parents.extend([episodes[-1]['parent']]*len(frames))
    X=np.asarray(X);Y=np.asarray(Y,dtype=np.int8);E=np.asarray(E,dtype=np.int32);parents=np.asarray(parents,dtype=np.int64)
    if not len(X)or len(set(Y.tolist()))!=2:raise ValueError('Need actual paid and failed baseline memory')
    scale=np.maximum(np.quantile(X,.75,axis=0)-np.quantile(X,.25,axis=0),FLOOR)
    np.savez_compressed(MODEL,features=X,rewards=Y,episodes=E,parents=parents,scale=scale)
    _write(META,dict(protocol=_hash(PLAN),model=_hash(MODEL),episodes=episodes,input_sha256=pins,
        rows=len(X),outcomes=dict(Counter(map(int,Y))),trajectory_outcomes=dict(Counter(e['scalar_reward']for e in episodes)),
        distinct_parents=len(set(parents.tolist())),skipped=dict(skips),cpu_s=process_time()-cpu,wall_s=perf_counter()-wall))
    print('TT585 dense actual memory',len(X),'frames',len(episodes),'receives',len(set(parents.tolist())),'parents',
        dict(Counter(e['scalar_reward']for e in episodes)),flush=True)


class Memory:
    def __init__(self):
        p=check();self.meta=_read(META)
        if self.meta['model']!=_hash(MODEL)or self.meta['protocol']!=_hash(PLAN):raise ValueError('Wrong episodic history')
        with np.load(MODEL,allow_pickle=False)as z:
            self.X=z['features'];self.Y=z['rewards'];self.E=z['episodes'];self.parents=z['parents'];self.scale=z['scale']
        self.indices={v:np.flatnonzero(self.Y==v)for v in (0,1)}
        self.trees={v:cKDTree(self.X[ix]/self.scale)for v,ix in self.indices.items()}
        self.head=head()

    def nearest(self,f,value,exclude=None):
        tree=self.trees[value];ix=self.indices[value];count=1
        while True:
            ds,ns=tree.query(f/self.scale,k=min(count,len(ix)))
            for d,n in zip(np.atleast_1d(ds),np.atleast_1d(ns),strict=True):
                i=int(ix[int(n)])
                if exclude is None or self.parents[i]!=exclude:return float(d)/np.sqrt(len(f)),i
            if count>=len(ix):return float('inf'),None
            count=min(2*count,len(ix))

    def decide(self,cut,exclude=None,flip=False):
        f=feature(cut);df,fi=self.nearest(f,0,exclude);dp,pi=self.nearest(f,1,exclude)
        proposed=head_choice(cut,self.head)
        keep=bool(dp<=df if not flip else df<=dp)
        return(0 if keep else proposed),dict(proposed=proposed,keep_baseline=keep,paid_distance=dp,failed_distance=df,
            paid_episode=None if pi is None else int(self.E[pi]),failed_episode=None if fi is None else int(self.E[fi]))


def cheap():
    m=Memory();p=local.course.check();rows=[]
    for split,cases in (('held_neighbor',[(i,c,v['label'])for i,c in enumerate(p['families'])for v in c['variants']if v['label'].startswith('test_')]),
                        ('held_parent',[(None,c,None)for c in p['unrelated']])):
        for i,c,v in cases:
            actual=local.observed(c,v,i)
            if actual is None:rows.append(dict(split=split,id=c['id'],variant=v,scorable=False));continue
            path=acquired.dest(c,0)if v is None else local.course.trial_path(i,v,0)
            cut=_read(path)['cut'];choice,why=m.decide(cut);headmode=why['proposed'];flipped,_=m.decide(cut,flip=True)
            target=actual['actual'][local.course.MODES.index(choice)];h=actual['actual'][local.course.MODES.index(headmode)]
            rows.append(dict(split=split,id=c['id'],variant=v,scorable=True,choice=choice,head_choice=headmode,
                evidence=why,stock=actual['actual'][0],selected=target,repair=h,label_flipped_choice=flipped))
    successes=sum(r.get('scorable',False)and not r['stock']['legal']and r['selected']['legal']for r in rows)
    losses=sum(r.get('scorable',False)and r['stock']['legal']and not r['selected']['legal']for r in rows)
    out=dict(protocol=_hash(PLAN),memory=_hash(MODEL),rows=rows,native_gate=successes>=2 and losses==0,
        actual_known_repairs_retained=successes,actual_known_paid_lost=losses,
        flipped_label_changes=sum(r.get('scorable',False)and r['choice']!=r['label_flipped_choice']for r in rows),
        summary={s:dict(assigned=sum(r['split']==s for r in rows),scorable=sum(r['split']==s and r['scorable']for r in rows),
            stock_paid=sum(r['split']==s and r.get('scorable',False)and r['stock']['legal']for r in rows),
            selected_paid=sum(r['split']==s and r.get('scorable',False)and r['selected']['legal']for r in rows))for s in ('held_neighbor','held_parent')})
    _write(ROOT/'cheap-results.json',out);print('TT585 fixed boundary',out['native_gate'],successes,losses,out['summary'],flush=True)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('task',choices=('seal','fit','cheap'));q=a.parse_args()
    result=globals()[q.task]()
    if q.task=='seal':print(_hash(PLAN),len(result['cases']),flush=True)
