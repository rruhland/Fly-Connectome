"""Append physically earned, student-visited teaching experience to TT503's five heads."""
from argparse import ArgumentParser
from collections import Counter,deque
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from . import tt503_factored_servo as phase,tt476_teacher_capacity as coach
from . import tt462_streak_match as match
from . import tt501_early_equilibrium as util
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes


ROOT=Path('artifacts/tt507_paid_phase_course');PLAN=ROOT/'protocol.json';INDEX=ROOT/'course-results.json'
STOCK=phase.base;M=coach.motor;MP=coach.MP;SEED=5071237;CAP=12
MODES=('pupil_first','mentor_first','mentor_all','pupil_first','mentor_first','mentor_all')


def find_shots():
    pool,raw=match.measured();_,_,seeds,deny,bounds,_=pool.reference.candidate_pool();G=STOCK.source.G
    known=set(G.manifests(before=507));
    for path in ROOT.parent.glob('tt[45][0-9][0-9]_*'):
        if path==ROOT:continue
        for k in ('**/protocol.json','*plan.json','*starts.json','*allocation.json','**/streak-*.json.gz','*allocation*.json'):
            known.update(path.glob(k))
    for f in sorted(known):
        d=_read(f);entries=list(G.fresh.records(d));
        for c in entries:
            i=c.get('id',c.get('release'));
            if isinstance(i,int):deny.add(i)
            seeds.update(c[k] for k in ('seed','reply_seed') if isinstance(c.get(k),int))
        # Some old plans contain the entire 8,000-shot distribution as a
        # resampling pool, not a reservation of every possible measurement.
        # Actual drawn cards are already excluded from the saved streak tapes.
        pool_ids=d.get('continuation_ids',[]) if isinstance(d,dict) else []
        if len(pool_ids)<=256:deny.update(v for v in pool_ids if isinstance(v,int))
    fp=lambda i:digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!='id'})
    fingerprints={fp(i) for i in deny if i in raw};ids=[];
    for i in sorted(pool.eligible(raw,deny,bounds)):
        if i%16!=10 or fp(i) in fingerprints:continue
        ids.append(i);fingerprints.add(fp(i))
    gen=np.random.default_rng(SEED);gen.shuffle(ids)
    if len(ids)<66:raise ValueError('Insufficient novel measured releases for the whole fixed course')
    def seed():
        while (r:=int(gen.integers(1,2**30))) in seeds:pass
        seeds.add(r);return r
    def make(i,j,w):return dict(pool.card(i,'full',j,seed()),opening='random',profile='reach',exposure=w,reply_seed=seed(),index=j)
    cohorts=[]
    for batch in range(3):
        C=[];widths=('lateral','compact','lateral','lateral','compact','lateral') if batch!=1 else ('compact','lateral','lateral','lateral','lateral','compact');
        for j,(w,mode) in enumerate(zip(widths,MODES,strict=True)):
            c=make(ids[6*batch+j],6*batch+j,w);C.append(dict(c,course_mode=mode,block=batch+1))
        cohorts.append(C)
    E=[make(i,j,'compact' if j%2==0 else 'lateral') for j,i in enumerate(ids[18:34])];res=ids[34:66];
    shots={str(c['id']):pool.rotate(raw[c['id']]) for c in [*E,*[q for b in cohorts for q in b]]};
    return cohorts,E,shots,res


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=v for k,v in p['pins'].items()):raise ValueError('Altered same-architecture or actual scope')
        return p
    ROOT.mkdir(parents=True,exist_ok=True);cohorts,assessment,shots,other=find_shots();original=phase.seal();protection=[];files=[]
    for w in ('compact','lateral'):
        eligible=[]
        for j,c in enumerate(original['assessment']):
            if c['exposure']!=w:continue
            f=phase.ROOT/f'streak-{j:02d}-phased.json.gz';r=_read(f);
            if r['complete'] and r['points'][0]['offers'] and r['points'][0]['counted_times']:
                eligible.append((j,c,f))
        if len(eligible)<3:raise ValueError('Missing original paid protection')
        for j,c,f in eligible[:3]:protection.append(dict(index=j,id=c['id'],scope=w,file=str(f)));files.append(f)
    p=dict(schema='tt507-chronological-executed-mentor-course-unchanged-factored-readout',seed=SEED,cohorts=cohorts,
           assessment=assessment,shots=shots,continuation_ids=other,protected=protection,middle_n=8,cap_answered=CAP,
           pins={str(f):_hash(f) for f in (Path(__file__),Path(phase.__file__),phase.PLAN,phase.WEIGHTS,phase.early.ROOT/'prior.npz',
                 STOCK.PLAN,STOCK.ROOT/'residual.npz',coach.PLAN,coach.BANK,coach.G.weights(coach.BANK),
                 Path(STOCK.local.partner.__file__),*files)},
           owner='Causal public referee score, not privileged ball/contact state, sets assigned teacher/pupil duty schedule. '
                 'Coaching is physically issued only during the original outward-facing search window/lease. No labels from unplayed '
                 'suggestions. Original TT503 phase index is replayed concurrently. Whole matched physical receipt whose teacher participated '
                 'must actually score before any labels from that receive append; official point wins are paid even without an answer. '
                 'No score/retry allocation by outcome. A capped final pending receipt is unresolved, not a fault.',
           train='Preserve every original TT503 key and phase head. Append chronological paid physically executed teacher references '
                 'minus exact cheap target to the same corresponding public-age head. Preserve all actually issued unsuccessful clocks separately. '
                 'Physical teacher strength and bank are frozen. After each block, only pupil bank adds new rows. Perform all blocks on first-try '
                 'assigned points, unless block 1 earns zero qualifying clocks (then stop technical invalidity).',
           exam='Same no-search architecture on held 16 complete streaks for original and final; original versus after 12 games also on first '
                'eight predetermined streaks. Qualifying own returns carry across won points, unplayed feeds and lets per TT462. Same postpractice '
                'final on six previously paid original TT503 streaks, baseline trusted signed record. Compare native exact opening and longer '
                'continuations, totals, median, playable zeros, missing feeds, retention and width. Endpoints fixed by chronology.')
    _write(PLAN,util.normalize(p));return _read(PLAN)


def checkpoint(block):return ROOT/f'phase-bank-{block}.npz'
def block_tape(block):return ROOT/f'practice-{block}.json.gz'
def block_credit(block):return ROOT/f'credit-{block}.json'


@lru_cache(maxsize=4)
def arrays(block):
    if block==0:
        _,keys,_=STOCK.bank()
        with np.load(phase.WEIGHTS) as r:return keys.copy(),r['targets'].astype(float),r['ages'].copy()
    with np.load(checkpoint(block)) as r:return r['keys'],r['targets'],r['ages']


def digest(block):
    return digest_json([_hash(STOCK.ROOT/'residual.npz'),_hash(phase.WEIGHTS)]) if block==0 else _hash(checkpoint(block))


@lru_cache(maxsize=4)
def heads(block):
    x,u,t=arrays(block);return {j:(cKDTree(x[t==j]),x[t==j],u[t==j]) for j in range(5)}


class Expanded(phase.Player):
    BLOCK=0

    def __init__(self,role):
        super().__init__('phased');self.heads=heads(self.BLOCK) if self.BLOCK else self.heads

    def inputs(self,x,q,ref):
        raw=self.observed.base(x,q);features=self.observed.key(x,q,ref,raw);base,age,_=self.prior.observe(x,q,raw)
        desired=base.copy()
        if age>=0:
            self.tree,self.keys,self.targets=self.heads[age];desired[:5]+=self.adjustment(features)
        return raw,features,base,age,desired


def teaches(mode,ordinal):
    if mode=='mentor_all':return True
    if mode=='pupil_first':return ordinal%2==1
    if mode=='mentor_first':return ordinal%3!=1
    raise ValueError('Unknown fixed press docket')


def limited(d,ref,stride,lo,hi):return np.clip((np.clip(d,lo,hi)-ref)/stride,-.8,.8)


def worker(cores,actual):coach.worker(tuple(cores),'teacher' if actual else 'direct')


def practice_point(j):
    c,s,block=j;keyboard=Expanded('phased');keyboard.heads=phase.banks('phased') if not block else heads(block)
    a,res=M.WORLD[0];cam,rig,stride,lo,hi=res;teacher=coach.TEACHER;
    if teacher is None:raise ValueError('Executed coaching must have the frozen trained mentor')
    a.launch(s,card=c);a.partner.reset(seed=c['seed']);eye=MP.Vision(rig,a.control_dt,raw=True);eye.eye=MP.LearnedOptics(eye.eye,coach.G.COURSE.OPTIC)
    ref=np.asarray(_read(STOCK.source.PLAN)['ready']);teacher.begin();teacher.serial=coach.SERIAL+c['index'];p0=teacher.priors.digest();
    log=[];A=[];N=[];nc=match.PointCounter(0);prior=-1;starts=[];t0=process_time();cap=False
    with patch.object(M.C.core,'draw',M.draw),STOCK.local.partner.enabled(N):
        for k in range(a.max_steps):
            q=a.joints.copy();x=MP.observed(eye,k,cam.capture() if k%2==0 else None,q);previous=tuple(keyboard.prior.samples)
            raw,feat,cheap,age,target=keyboard.inputs(x,q,ref);ord=len(nc.times);may=teaches(c['course_mode'],ord);
            if ord!=prior:
                prior=ord;teacher.best=None;teacher.next=0;starts.append(dict(ordinal=ord,tick=k,assigned_mentor=may));
            goal=target;claim=False;search_calls=len(teacher.notes);
            if may and (age==0 or teacher.best is not None and 0<=k-teacher.tick<teacher.lease):
                teacher.samples=deque(previous,maxlen=7);teacher.next=k if age==0 else k+1
                new=teacher.step(k,eye.eye,x,q,ref,raw)
                claim=teacher.best is not None and 0<=k-teacher.tick<teacher.lease and age>=0
                if claim:goal=np.asarray(new)
            else:teacher.engine.observe(k,eye.eye,q,ref.copy())
            if claim and (not may or age<0):raise ValueError('Claimed teacher effect outside its actual causal phase')
            issued=limited(goal,ref,stride,lo,hi);guess=limited(target,ref,stride,lo,hi);
            applied=bool(claim and np.max(abs(issued-guess))>1.e-10);
            if claim and (np.shape(goal)!=(6,) or not np.all(np.isfinite(goal))):raise ValueError('Mentor reference is not feasible/finite')
            log.append(dict(t=k,ordinal=ord,actual_owned=claim,nonidentical=applied,age=age,
                key=feat.tolist() if claim else None,target=goal.tolist() if claim else None,cheap=cheap.tolist() if claim else None,
                ref=ref.tolist() if claim else None,student_u=guess.tolist() if claim else None,
                material=bool(claim and np.max(abs(issued-guess))>.025),opponent_x=None if x is None else x.tolist(),q=q.tolist(),u=issued.tolist(),
                teacher_search=len(teacher.notes)-search_calls));
            _,_,over,censor,meta=a.exchange(issued,MP.FAR_COMMAND);A.append(issued.tolist());nc.observe(meta['events']);
            ref=np.clip(ref+issued*stride,lo,hi);
            if over or censor:break
            if len(nc.times)>=CAP and any(e['kind']=='legal_return' for e in meta['events']):
                if sum(e['powered'] for e in rally_outcomes(a.events))>=CAP:cap=True;break
    if teacher.priors.digest()!=p0:raise ValueError('Physical instructor self-updated while serving as controlled mentor')
    r=dict(actions=A,events=a.events,placements=a.point_placements(),public=log,ownership=starts,cap_answered=cap,
           teacher_searches=len(teacher.notes),parent=digest(block),calibration=[stride.tolist(),lo.tolist(),hi.tolist()]);
    out=dict(id=c['id'],card=c,shot=s,record=r,parent_block=block,cpu=process_time()-t0,actually_legal=len(nc.times));
    audit(out);return util.normalize(out)


def audit(out):
    d=out['record'];P=d['placements']['delivered'];O=rally_outcomes(d['events']);
    if len(P)!=len(O) or out['actually_legal']!=sum(q['legal'] for q in O):raise ValueError('Actual deliveries or legal credit mismatch')
    rows=d['public'];stage=[];stride,lo,hi=map(np.asarray,d['calibration']);
    for i,(p,r) in enumerate(zip(P,O,strict=True)):
        start=60.*p['far_contact']['time'];far_end=(60.*P[i+1]['far_contact']['time'] if i+1<len(P) else len(rows));
        end=min(far_end,60.*p['near_contact']['time']) if p['near_contact'] else far_end
        claim=[s for s in rows if start<=s['t']<end and s['ordinal']==i and s['actual_owned']];
        # Native timing only audits which issued controls preceded the real contact;
        # no native clock aligns the learned feature, intended action or age.
        if any(not teaches(out['card']['course_mode'],i) or a['age']<0 for a in claim):
            raise ValueError('Incompatible coach duty/phase counted')
        owned=sum(z['nonidentical'] for z in claim);
        led_from_pupil=bool(i and not stage[-1]['executed'] and stage[-1]['legal'] and owned);
        stage.append(dict(ordinal=i,claim=[x['t'] for x in claim],executed=owned,material=sum(z['material'] for z in claim),legal=r['legal'],powered=r['powered'],reward=r['reward'],
                          student_created=led_from_pupil,exposure=p['observed_lane'],early_terminal_reason=None))
    accounted={k for s in stage for k in s['claim']};uncredited=[s['t'] for s in rows if s['actual_owned'] and s['t'] not in accounted];
    valid=np.asarray([s['u'] for s in rows]);
    if not np.array_equal(valid,d['actions']):raise ValueError('Grade used a never-issued mentoring label')
    for q in rows:
        if not q['actual_owned']:continue
        # Public actuator convention verified on every physically owned clock.
        if not np.array_equal(limited(np.asarray(q['target']),np.asarray(q['ref']),stride,lo,hi),q['u']):
            raise ValueError('Teacher reference is not the one physically emitted through the recorded rails')
    return stage,uncredited


def gather(block,cores):
    p=seal();F=block_tape(block);C=p['cohorts'][block-1];rows=_read(F) if F.exists() else dict(plan=_hash(PLAN),parent=digest(block-1),rows=[]);
    if rows['plan']!=_hash(PLAN) or rows['parent']!=digest(block-1):raise ValueError('Changed chronological pupil checkpoint')
    ready={q['id']:q for q in rows['rows']};J=[(c,p['shots'][str(c['id'])],block-1) for c in C if c['id'] not in ready];
    if J:
        with get_context('spawn').Pool(len(cores),initializer=worker,initargs=(cores,True)) as pool:
            for q in pool.imap_unordered(practice_point,J,chunksize=1):
                ready[q['id']]=q;rows['rows']=[ready[c['id']] for c in C if c['id'] in ready];_write(F,rows)
                g,w=audit(q);print('TT507 practice',block,q['id'],q['card']['exposure'],q['card']['course_mode'],q['actually_legal'],
                   sum(z['executed']>0 and z['legal'] for z in g),sum(z['student_created'] for z in g),q['record']['teacher_searches'],flush=True)
    return rows


def learn(block):
    p=seal();raw=_read(block_tape(block));old,desired,age=arrays(block-1);X=[];Y=[];T=[];L=[];C=Counter();
    positive=Counter();negative=Counter();
    for r in raw['rows']:
        scope=r['card']['exposure'];d=r['record'];z,uncredited=audit(r);S=d['public'];P=[];C.update(played=1,total_public_ticks=len(S),searches=d['teacher_searches'],
            confirmed_legal=r['actually_legal'],actual_caps=d['cap_answered'],raw_unassigned=len(uncredited));
        for q in z:
            C['active_teacher_receipts']+=q['executed']>0;C['student_origin_receipts']+=q['student_created'];
            # Same physiologically achievable target phase as TT503, teacher clock
            # and actual applied rate audited on the exact real successful receive.
            if q['legal'] and q['executed']:
                C['legal_teacher_receipts']+=1;C['powered_teacher_receipts']+=q['powered'];
                C['student_origin_paid']+=q['student_created'];
                for t0 in q['claim']:
                    u=S[t0];
                    if u['opponent_x'] is None or u['opponent_x'][4]>=-.9:continue
                    X.append(u['key']);Y.append(np.asarray(u['target'][:5])-np.asarray(u['cheap'][:5]));T.append(u['age']);P.append(t0);positive[scope]+=1;
            elif q['executed']:
                C['negative_teacher_receipts' if q['reward'] is not None else 'unresolved_teacher_receipts']+=1
                if q['reward'] is not None:negative[scope]+=len(q['claim'])
        L.append(dict(id=r['id'],branch=r['card']['course_mode'],scope=scope,receipts=z,positive_public_clocks=P,
                      unexplained_or_postreceive_teacher_clocks=uncredited,cpu=r['cpu']));
    if X:
        Z=np.vstack((old,X));U=np.vstack((desired,Y));V=np.r_[age,T];
    else:Z,U,V=old,desired,age
    state=checkpoint(block);tmp=ROOT/f'tmp-phase-{block}.npz';
    if not state.exists():
        np.savez_compressed(tmp,keys=Z,targets=U,ages=V);tmp.replace(state)
    else:
        with np.load(state) as saved:
            if any(not np.array_equal(saved[k],a) for k,a in [('keys',Z),('targets',U),('ages',V)]):
                raise ValueError('Stored chronological phase checkpoint changed')
    out=util.normalize(dict(plan=_hash(PLAN),physical=_hash(block_tape(block)),parent=digest(block-1),checkpoint=_hash(state),
        counts=C,added=len(X),new_phase_counts=Counter(T),chronological_head_sizes=Counter(V),
        cpu=sum(x['cpu'] for x in raw['rows']),positive_issued_clocks_by_width=positive,
        failed_issued_clocks_by_width=negative,ledger=L));
    if block_credit(block).exists() and _read(block_credit(block))!=out:raise ValueError('Changed paid lessons on resume')
    _write(block_credit(block),out);print('TT507 compiled block',block,out['added'],out['counts'],flush=True);return out


def train(cores):
    p=seal();results=[]
    for block in range(1,len(p['cohorts'])+1):
        gather(block,cores);q=learn(block);results.append(q)
        _write(INDEX,dict(protocol=_hash(PLAN),completed=len(results),positive=sum(x['added'] for x in results),blocks=results,
                          stop='Mentor emitted no actually paid training targets' if block==1 and not q['added'] else None))
        if block==1 and not q['added']:break
    return results


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal','train'));p.add_argument('--cores',nargs='+',type=int,default=[2,4]);a=p.parse_args();
    if a.stage=='seal':seal()
    else:train(tuple(a.cores))
