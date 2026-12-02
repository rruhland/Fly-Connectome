"""Teach the center pupil from real physical takeovers on the states it reaches."""
from argparse import ArgumentParser, Namespace
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from . import tt399_central_direct as center, tt399_central_report as physical
from .tt39_turn_time import turn_time
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt404_center_handoff')
PLAN=ROOT/'protocol.json'
FIT=ROOT/'fit.json'
MODEL=ROOT/'residual.npz'
SOURCE=center.teacher.SOURCE
G,MP=center.G,center.MP
N=6
SEED=404021219
DEPTH=-.78
COACHED_OFFERS=3
K=24


def seal():
    if PLAN.exists():
        q=_read(PLAN)
        if any(_hash(Path(f))!=v for f,v in q['pins'].items()):raise ValueError('Changed curriculum or reached-state course')
        return q
    from . import tt388_direct_transfer as earlier
    if not (center.ROOT/'results.json').exists():raise ValueError('Conclude TT399 before this new course')
    root403=Path('artifacts/tt403_direct_coverage/active-plan.json');old=center.mixed.h.old.base.low.pool
    raw=old.measured_launches(G.FEEDS);_,_,seen,deny,limit,_=old.reference.candidate_pool()
    sources=set(G.manifests(before=404))|{root403}
    for p in sources:
        for z in G.fresh.records(_read(p)):
            i=z.get('id',z.get('release'))
            if isinstance(i,int):deny.add(i)
            seen.update(z[k] for k in ('seed','reply_seed') if isinstance(z.get(k),int))
    for q in (*center.seal()['decks'].values(),*earlier.assign()['decks'].values()):deny.update(x['id'] for x in q['assessment'])
    rng=np.random.default_rng(SEED);pool=[i for i in old.eligible(raw,deny,limit) if i%16==6]
    if len(pool)<N*3:raise ValueError('Insufficient raw reserve for all central and wide roles')
    ids=rng.choice(pool,N*3,replace=False).tolist()
    def rs():
        while (k:=int(rng.integers(1,2**30))) in seen:continue
        seen.add(k);return k
    def deck(sequence):
        cards=[dict(old.card(i,'full',j,rs()),opening='random',profile='reach',reply_seed=rs()) for j,i in enumerate(sequence)]
        return dict(assessment=cards,shots={str(i):old.rotate(raw[i]) for i in sequence},cap=G.CAP)
    decks={key:deck(ids[j*N:(j+1)*N]) for j,key in enumerate(('practice','central','wide'))}
    pin=(Path(__file__),Path(center.__file__),center.PLAN,center.MODEL,center.FIT,center.ROOT/'results.json',
         SOURCE,G.weights(SOURCE),root403,G.FEEDS,center.mixed.PLAN)
    q=dict(schema='tt404-physical-paid-takeover-then-withdrawal',pins={str(f):_hash(f) for f in pin},seed=SEED,
           decks=decks,teacher_public_takeover_depth_y_m=DEPTH,max_actual_coaching_invitations_per_point=COACHED_OFFERS,
           method='All six independent central practice launches are played with the TT399 pupil through the first stable '
                  'inward optical depth, then the existing ordinary stock actor actually controls the real joints. It can '
                  'use its normal public-sensor planner only during this training. Authority returns on outgoing visual '
                  'motion or bounded timeout. At most three windows per full point; do not cap or truncate the physical '
                  'point to force a score. Use only verified corrective commands actually issued before a true paid reversal. '
                  'The same pupil plays without any takeover on every matched practice card. Do not train from this control.',
           deployment='The fixed local residual over the same body/camera input predicts one normalized joint correction '
                      'per tick from paid physically executed lessons, no depth gate at deployment other than the original '
                      'visible inbound selector. No near-side teacher, trajectory, model rollout, game flag or reward input. '
                      'Compare complete six-point central and six-point wider held cohorts against the same pupil before fit. '
                      'Model, near readiness, real opponent effort and achieved flight distributions remain explicit.',
           advancement='A useful teaching packet requires at least three actual paid and answered corrected receptions from at '
                       'least two independently assigned starts. Fewer earns only the completed point ledger. No repeat, '
                       'later horizon change, threshold retune, or alternate excitation on failed cohort.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,q)
    for s,d in decks.items():_write(ROOT/(s+'-plan.json'),d)
    print('TT404 actual independent IDs',ids,flush=True);return _read(PLAN)


def teach_play(*a,**kw):
    physical_arm,actor,stride,lo,hi=a[0],a[10],*map(np.asarray,a[3:6]);pupil=center.PhaseField()
    step=actor.step;engine=actor.engine; exchange=physical_arm.exchange
    labels=[]; attempts=[]; window=None; own=0; seen=0
    def track(t,eye,x,q,ref,raw):
        nonlocal window,seen
        u,k,sign=pupil.command(x,q,ref,stride,lo,hi);goal=np.clip(ref+stride*u,lo,hi)
        if window is not None and (x is not None and (x[4]>.9 or x[1]<-1.78) or t-window['tick']>=27):
            window=None;actor.best=None
        if (window is None and seen<COACHED_OFFERS and x is not None and x[4]<-.9 and -1.10<x[1]<DEPTH
            and (not attempts or attempts[-1]['prior_actual_own']<own)):
            window=dict(tick=t,prior_actual_own=own,trigger=x.tolist());attempts.append(window);seen+=1
            actor.best=None;actor.next=t
        if window is None:
            # The teacher can inherit only this true chronological optical/encoder history.
            engine.observe(t,eye,q,ref.copy())
        else:goal=step(t,eye,x,q,ref,raw)
        labels.append(dict(tick=t,phase=sign,key=k.tolist() if k is not None else None,base_u=u.tolist(),
                           owner=window['tick'] if window is not None else None,
                           x=x.tolist() if x is not None else None,q=q.tolist(),ref=ref.tolist()))
        return goal
    def exchange_once(u,f):
        nonlocal own
        v=exchange(u,f)
        if any(q['kind']=='legal_return' and q['side']==1 for q in v[4]['events']):own=MP.audit(physical_arm.events,opening_side=1)['learner']
        return v
    with patch.object(actor,'step',track),patch.object(physical_arm,'exchange',exchange_once):
        row=STOCK(*a,**kw)
    if len(labels)!=len(row['actions']) or own!=row['score']['learner']:raise ValueError('Synchronized actual coaching clocks left the official score')
    row['tt404']=dict(teaching=True,attempts=attempts,sensor=labels,policy_sha256=pupil.policy_hash)
    return row


STOCK=MP.play


class Corrected(center.PhaseField):
    def __init__(self):
        super().__init__(); f=_read(FIT)
        self.policy_hash=_hash(MODEL)
        if f['model_sha256']!=self.policy_hash or f['plan']!=_hash(PLAN):raise ValueError('Unsealed corrected endpoint')
        with np.load(MODEL) as d:self.x,self.y,self.g=(d[k] for k in ('key','delta','groups'))
        self.tree=cKDTree(self.x)

    def command(self,x,q,ref,stride,lower,upper):
        u,k,s=super().command(x,q,ref,stride,lower,upper)
        if s!=-1:return u,k,s
        d,i=self.tree.query(k,k=K);v=self.x[i]-k
        w=np.exp(-.5*(d/max(.40,d[6]))**2);_,g,n=np.unique(self.g[i],return_inverse=True,return_counts=True);w/=np.sqrt(n[g]);w/=w.sum()
        mean=w@v; y0=w@self.y[i];z=v-mean; est=y0-mean@np.linalg.solve(z.T@(w[:,None]*z)+.12*np.eye(len(k)),z.T@(w[:,None]*(self.y[i]-y0)))
        # Continuous support for actual corrective signed deltas; never a hidden phase or case flag.
        strength=np.exp(-.28*d[0]**2); out=u.copy();out[:5]+=strength*np.clip(est,-.50,.50)
        self.calls['learned_correction']+=1
        return np.clip((np.clip(ref+stride*np.clip(out,-.8,.8),lower,upper)-ref)/stride,-.8,.8),k,s


def play(scope,role):
    p=seal(); d=p['decks'][scope];plan=ROOT/(scope+'-plan.json');f=ROOT/f'{scope}-{role}.json.gz';teacher=role=='teach'
    if scope!='practice' and not _read(FIT)['enough']:raise ValueError('No actually earned correction packet to assess')
    if _read(plan)!=d:raise ValueError('Changed practice and evaluation source')
    def records(fp):
        if Path(fp)!=G.FEEDS:raise ValueError('Unexpected measured archive')
        return {int(i):v for i,v in d['shots'].items()}
    base=None if teacher else Corrected() if role=='corrected' else center.PhaseField();call=teach_play if teacher else center.direct.play(base)
    judge=center.teacher.game; actor=judge.ContinuePlayer if teacher else center.direct.Checkpoint
    a=Namespace(n=N,mode='frozen',deck='assessment',cap=d['cap'],feeds=G.FEEDS,resume=f.exists())
    with patch.object(MP,'measured_launches',records),patch.object(MP,'play',call):
        if scope!='wide':
            with (center.speed.enabled(),patch.object(center.core,'draw',center.central_draw),patch.object(judge,'full',center.core),
                  patch.object(MP,'DeepField',lambda *a,**kw:None) if not teacher else nullcontext()):
                judge.evaluate(a,SOURCE,plan,f,'full',actor)
        else:
            with (patch.object(center.mixed,'ROOT',ROOT/'wide-context'),patch.object(center.mixed,'seal',lambda:dict(full_active=d)),
                  patch.object(center.mixed,'N',N),patch.object(MP,'DeepField',lambda *a,**kw:None),
                  patch.object(G,'ContinuePlayer',center.direct.Checkpoint)):
                context=ROOT/'wide-context';context.mkdir(exist_ok=True);s=context/'active-plan.json'
                if not s.exists():s.write_bytes(plan.read_bytes())
                center.direct.benchmark.play(SOURCE,f,'mixed')
    d=center.mixed.h.finished(f,N);print('TT404',scope,role,[(q['score']['learner'],q['score']['opponent']) for q in d['rows']],flush=True)
    return d


def credit():
    p=seal();f=ROOT/'practice-teach.json.gz';d=center.mixed.h.finished(f,N);tape=center.mixed.h.finished(ROOT/'practice-base.json.gz',N)
    rows=[]; result=[]
    for q,old in zip(d['rows'],tape['rows'],strict=True):
        book=q['tt404'];u=np.array(q['actions']);r=q['placements']['delivered'];last={x['leg']:x for x in r};sol=[]
        if old['shot']!=q['shot']:raise ValueError('Practice roles are not physically paired')
        for a in book['attempts']:
            t=a['tick'];i=a['prior_actual_own'];factual=last.get(i);previous=old['placements']['delivered']; prior=next((h for h in previous if h['leg']==i),None)
            lines=[z for z in book['sensor'] if z['owner']==t]; diff=next((z['tick'] for z in lines if np.max(abs(u[z['tick']]-z['base_u']))>.002),None)
            own=bool(factual and factual['near_landed']); answer=own and i+1 in last; support=[]
            if factual:
                receive=factual['far_contact']['time'];verify_touch=factual['near_contact']['time']/center.DT if factual['near_contact'] else -1
                cut=turn_time([(z['tick'],z['x']) for z in book['sensor'][t:t+37]])
                support=[z for z in lines if own and z['phase']==-1 and z['key'] is not None and receive<=z['tick']*center.DT
                         and cut is not None and z['tick']<=cut+.25]
            # Require a physical correction actually issued, then mark its public paid receive as eligible.
            if not answer or diff is None or diff>verify_touch or not any(z['tick']>=diff for z in support):support=[]
            for z in support:
                e=z['tick'];rows.append((z['key'],u[e,:5]-np.asarray(z['base_u'])[:5],q['shot']['id']))
            same=bool(factual and prior and center.mixed.h.arrival(q['events'],factual)==center.mixed.h.arrival(old['events'],prior))
            sol.append(dict(tick=t,leg=i,actually_paid=own,powered_answer=answer,matched_original_input=same,
                            original_paid=bool(prior and prior['near_landed']) if same else None,
                            first_different_reference=diff,new_examples=len(support),
                            physical_receive=factual,scored_point=[q['score']['learner'],q['score']['opponent']]))
        observed=physical.tally(dict(q,tt386={'readouts':{'coached_windows':len(sol)}}),'central')
        unassisted=physical.tally(old,'central')
        result.append(dict(id=q['shot']['id'],attempts=sol,teaching_full_point=observed['return_count'],old_full_point=unassisted['return_count'],
                           teaching_counts=observed['counts'],old_counts=unassisted['counts']))
    contributing={r['id'] for r in result if any(a['new_examples'] for a in r['attempts'])}; packets=sum(a['new_examples']>0 for r in result for a in r['attempts']); enough=bool(packets>=3 and len(contributing)>=2 and len(rows)>=K)
    if enough:
        k,u,g=map(np.asarray,zip(*rows,strict=True));np.savez_compressed(MODEL,key=k,delta=u,groups=g)
    out=dict(plan=_hash(PLAN),teaching_tape=_hash(f),rows=result,paid_teacher_packets=packets,teaching_releases=sorted(contributing),
             new_labels=len(rows),enough=enough,model_sha256=_hash(MODEL) if enough else None)
    _write(FIT,out);print('TT404 factual earned',packets,len(rows),len(contributing),'opens',enough,flush=True);return out


def run():
    seal();play('practice','teach');play('practice','base')
    if not credit()['enough']:return
    for k in ('central','wide'):
        for r in ('base','corrected'):play(k,r)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal','train','all','practice-teach','practice-base','central-base','central-corrected','wide-base','wide-corrected'));act=p.parse_args().stage
    if act=='all':run()
    elif act=='seal':seal()
    elif act=='train':credit()
    else:play(*act.split('-'))
