"""Carry the recurrent direct pupil through actual mixed-opponent assisted practice."""
from argparse import ArgumentParser,Namespace
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt425_carried_history as narrower, tt423_state_history as recurrent
from . import tt406_wide_handoff as precedent
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt427_mixed_history')
PLAN=ROOT/'protocol.json'
COURSE=ROOT/'course.json'
BLOCKS=tuple(f'practice-{j+1}' for j in range(4))
N={**{k:12 for k in BLOCKS},'broad':24,'narrow':16}
L,G,MP=precedent.L,precedent.G,precedent.MP
MENTOR=precedent.WIDE
STOCK=MP.play
ASSESS_SOURCE=precedent.CENTRAL
ENTRY=narrower.ROOT/(narrower.BLOCKS[-1]+'-readout.npz')
SEED=4271203
EARLY=-.505
HELP_CAP=3
MAX_TICKS=27


def roster():
    ref=L.h.old.base.low.pool;raw=ref.measured_launches(G.FEEDS)
    _,_,seeds,deny,bounds,_=ref.reference.candidate_pool()
    manifests=list(G.manifests(before=427))
    for path in manifests:
        for x in G.fresh.records(_read(path)):
            i=x.get('id',x.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(x[k] for k in ('seed','reply_seed') if isinstance(x.get(k),int))
    def fingerprint(i):return digest_json({k:v for k,v in ref.rotate(raw[i]).items() if k!='id'})
    shapes={fingerprint(i) for i in deny if i in raw};pool=[]
    for i in sorted(ref.eligible(raw,deny,bounds)):
        if i%16!=6 or fingerprint(i) in shapes:continue
        shapes.add(fingerprint(i));pool.append(i)
    rng=np.random.default_rng(SEED)
    def rs():
        while (s:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(s);return s
    def make(ident,j):
        return dict(ref.card(ident,'full',j,rs()),opening='random',profile='reach',reply_seed=rs())
    # Independent measured releases and independent historical opponent seeds.
    # Strata are the *original requested x*, not any far solver success or score.
    independent=rng.permutation(pool).tolist()
    early=[make(i,j) for j,i in enumerate(independent[:144])]
    mix=sorted(((float(L.OP.draw(c,0)[0]),c) for c in early),key=lambda t:t[0])
    chosen={k:[] for k in N};quad={}
    for group,indices in enumerate(np.array_split(np.arange(len(mix)),4),1):
        q=list(rng.permutation(indices));at=0
        for k in (*BLOCKS,'broad'):
            slots=N[k]//4
            for r in q[at:at+slots]:
                x,c=mix[r];chosen[k].append(dict(c));quad[str(c['id'])]=dict(opening_requested_x=x,quartile=group)
            at+=slots
    narrow=sorted(((float(narrower.assay.wider.wider.STOCK_DRAW(c,0)[0]),c)
                 for j,i in enumerate(independent[144:224]) for c in [make(i,j)]),key=lambda z:z[0])
    for group,indices in enumerate(np.array_split(np.arange(len(narrow)),4),1):
        for j in rng.choice(indices,len(chosen['broad'])//6,replace=False):
            x,c=narrow[j];chosen['narrow'].append(dict(c));quad[str(c['id'])]=dict(opening_requested_x=x,quartile=group)
    result={}
    for k,cs in chosen.items():
        rng.shuffle(cs);cards=[dict(c,index=j) for j,c in enumerate(cs)]
        if len(cards)!=N[k]:raise ValueError('Incomplete fixed course')
        actual=(narrower.assay.wider.wider.STOCK_DRAW if k=='narrow' else L.OP.draw)
        if any(actual(c,0)[0]!=quad[str(c['id'])]['opening_requested_x'] for c in cards):
            raise ValueError('Card renumbering changed original physical request law')
        result[k]=dict(assessment=cards,shots={str(c['id']):ref.rotate(raw[c['id']]) for c in cards},cap=G.CAP)
    return result,quad,dict(past_manifests=len(manifests),allowed_new_count=len(pool),
                           wide_candidate_requests=144,narrow_candidate_requests=80)


def ancestry():
    return [*recurrent.sources(),*(narrower.ROOT/f'{k}.json.gz' for k in narrower.BLOCKS)]


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('Changed fitted readout or course arguments')
        return p
    decks,met,allocation=roster()
    p0=_read(narrower.ROOT/(narrower.BLOCKS[-1]+'-update.json'))
    if p0['after']!=_hash(ENTRY):raise ValueError('Wrong factual TT425 endpoint')
    refs=[Path(__file__).resolve().relative_to(Path.cwd()),Path(recurrent.__file__),Path(narrower.__file__),
          recurrent.PLAN,recurrent.MODEL,ENTRY,narrower.PLAN,L.PLAN,MENTOR,G.weights(MENTOR),ASSESS_SOURCE,G.weights(ASSESS_SOURCE),
          G.COURSE.OPTIC,G.FEEDS,*ancestry()]
    p=dict(schema='tt427-recurrent-direct-broad-continued-practice',decks=decks,opening_roster=met,allocation=allocation,
       seed=SEED,pins={str(x):_hash(x) for x in refs},parent='full TT425 final, unchanged feature and ridge basis',
       description='Four blocks of 12 genuine complete stochastic TT381 mixed practice games. Use the high-varied actual TT352 '
                   'servo/teacher policy already shown to pay in TT410. The learner drives movements outside active teaching windows '
                   'and updates only at each block boundary. At a publicly visible initial inward camera cue near −.505 m, '
                   'make up to three prospective invitations per point, moderate probability based on public prior motor-neighbor support '
                   'as in TT408. This is teacher-assisted practice, not unassisted ability. Every paid and powered training decision '
                   'uses the original TT423 forecontact feature and retention weights and additive ridge statistics. Retain all real '
                   'early/late misses, actual shadow and issued controls, motor memory and failed far targets. If a complete block '
                   'gets no actually altered and paid-and-powered teaching acts, do not continue sham teaching.',
       exam='All 24 completely new actual mixed releases and separate 16 independently measured narrower TT256 wider-stock releases '
            'are paid full teacher-free matches with identical powered opponent tracks at launch. Preserve every physical failure, '
            'teacher-free median and number of extensive points, native coverage, and earned identical-receipt transitions. '
            'Do not optimize any fit decision on these assessments.')
    ROOT.mkdir(exist_ok=True,parents=True)
    for k,d in decks.items():_write(ROOT/(k+'-plan.json'),d)
    _write(PLAN,p);print('TT427 seal',allocation,{k:[x['id'] for x in d['assessment']] for k,d in decks.items()},flush=True)
    return p


def regenerate():
    src=ancestry();x,y,w,g=recurrent.examples(_read(f) for f in src)
    a,b=narrower.stats(x,y,w);a+=3*np.eye(len(a))
    with np.load(ENTRY) as m:
        if not np.allclose(np.linalg.solve(a,b),m['coef'],atol=1e-10,rtol=0):
            raise ValueError('Inherited raw physical equations do not reconstruct its true acting policy')
    return a,b,len(x),g


def teach(current):
    def act(*a,**kw):
        arm,mentor,stride,lo,hi=a[0],a[10],*map(np.asarray,a[3:6])
        pupil=recurrent.Pupil(current);plain=precedent.C.PhaseField();step,exchange,engine=mentor.step,arm.exchange,mentor.engine
        log=[];attempt=[];considered=set();active=None;own=0;used=0;card=a[7]
        def steer(t,eye,x,q,ref,raw):
            nonlocal active,used
            u,key,phase=pupil.command(x,q,ref,stride,lo,hi);v,_,_=plain.command(x,q,ref,stride,lo,hi)
            desired=np.clip(ref+stride*u,lo,hi)
            if active is not None and ((x is not None and (x[4]>.9 or x[1]<-1.78)) or t-active['clock']>=MAX_TICKS):
                active=None;mentor.best=None
            if active is None and own not in considered and x is not None and key is not None and x[4]<-.9 and -1.10<x[1]<EARLY:
                considered.add(own);d=float(pupil.tree.query(key,k=1)[0]);p=.55+.38*(-np.expm1(-.65*d*d))
                z=float(np.random.default_rng([card['reply_seed'],SEED,own]).random())
                invited=bool(used<HELP_CAP and z<p)
                o=dict(clock=t,prior_own=own,own_body_support=d,p_invite=float(p),draw=z,invited=invited,
                       exhausted_budget=used>=HELP_CAP,camera=x.tolist());attempt.append(o)
                if invited:active=o;used+=1;mentor.best=None;mentor.next=t
            if active is None:engine.observe(t,eye,q,ref.copy())
            else:desired=step(t,eye,x,q,ref,raw)
            log.append(dict(tick=t,owner=None if active is None else active['clock'],phase=phase,
                            key=None if key is None else key.tolist(),plain=v.tolist(),student=u.tolist(),
                            camera=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist()))
            return desired
        def real_exchange(u,f):
            nonlocal own
            r=exchange(u,f)
            if any(e['kind']=='legal_return' and e['side']==1 for e in r[-1]['events']):
                own=MP.audit(arm.events,opening_side=1)['learner']
            return r
        with patch.object(mentor,'step',steer),patch.object(arm,'exchange',real_exchange):
            r=STOCK(*a,**kw)
        if len(log)!=len(r['actions']) or own!=r['score']['learner'] or used>HELP_CAP:
            raise ValueError('Actual practice changed control or score chronology')
        r['tt408']=dict(entrance=pupil.policy_hash,teaching_only=True,consideration=attempt,sensor=log)
        return r
    return act


@contextmanager
def mixed(p,stage):
    d=p['decks'][stage];folder=ROOT/(stage+'-context');folder.mkdir(exist_ok=True,parents=True)
    s=folder/'active-plan.json'
    if not s.exists():_write(s,d)
    elif _read(s)!=d:raise ValueError('Changed independently assigned physical course')
    with patch.object(L,'ROOT',folder),patch.object(L,'N',N[stage]),patch.object(L,'seal',lambda:dict(full_active=d)):
        yield


def process(stage,role,current):
    p=seal();deck=p['decks'][stage]
    f=ROOT/(stage+'.json.gz' if stage in BLOCKS else stage+'-'+role+'.json.gz')
    training=stage in BLOCKS;expected=_hash(current)
    if f.exists() and any((r['tt408']['entrance'] if training else r['tt386']['policy_sha256'])!=expected for r in _read(f)['rows']):
        raise ValueError('Incomplete practice cannot resume under a different carried pupil')
    from contextlib import nullcontext
    act=teach(current) if training else precedent.C.direct.play(recurrent.Pupil(current))
    with patch.object(MP,'play',act), (nullcontext() if training else patch.object(MP,'DeepField',lambda *a,**k:None)):
        if stage!='narrow':
            with mixed(p,stage), (nullcontext() if training else patch.object(G,'ContinuePlayer',precedent.C.direct.Checkpoint)):
                precedent.C.direct.benchmark.play(MENTOR,f,'mixed')
        else:
            args=Namespace(n=N[stage],mode='frozen',deck='assessment',cap=deck['cap'],feeds=G.FEEDS,resume=f.exists())
            judge=precedent.C.teacher.game
            def records(q):
                if Path(q)!=G.FEEDS:raise ValueError('Changed launch archive')
                return {int(k):v for k,v in deck['shots'].items()}
            with (precedent.C.speed.enabled(),patch.object(precedent.C.core,'draw',narrower.assay.wider.wider.STOCK_DRAW),
                  patch.object(judge,'full',precedent.C.core),patch.object(MP,'measured_launches',records)):
                judge.evaluate(args,ASSESS_SOURCE,ROOT/'narrow-plan.json',f,'full',precedent.C.direct.Checkpoint)
    a=L.h.finished(f,N[stage])
    if a['cards']!=deck['assessment']:raise ValueError('Changed sealed actual course')
    if not training and any(r['searches'] or r['planner'] or r['tt386']['candidate_rollouts'] for r in a['rows']):
        raise ValueError('Expected teacher-free causal direct control')
    return a,f


def teaching_counts(tape):
    c=Counter();points=[]
    for r in tape['rows']:
        rec=r['tt408']; own={d['leg']:d for d in r['placements']['delivered']};u=np.asarray(r['actions']);a=[]
        by={}
        for opt in rec['sensor']:
            if opt['owner'] is not None:by.setdefault(opt['owner'],[]).append(opt)
        for k in rec['consideration']:
            j,start=k['prior_own'],k['clock'];o=own.get(j);answered=bool(o and o['near_landed'] and j+1 in own)
            q=by.get(start,[]);diff=next((v['tick'] for v in q if np.max(abs(u[v['tick']]-v['student']))>.002),None)
            credit=bool(k['invited'] and answered and diff is not None and diff*recurrent.DT<o['near_contact']['time'])
            c.update(dict(actual_invitation=k['invited'],actual_material_override=diff is not None,
                          actual_teacher_used_earned_powered=credit,receipt_was_delivered=bool(o)))
            a.append(dict(leg=j,tick=start,invited=k['invited'],actual_first_different_command=diff,
                          official_paid=bool(o and o['near_landed']),actual_powered=answered,teaching_credit=credit))
        points.append(dict(id=r['shot']['id'],observations=a))
    return dict(c),points


def train():
    p=seal();start=process_time();a,b,total,ids=regenerate();cur=ENTRY;history=[]
    for stage in BLOCKS:
        d,fp=process(stage,'train',cur)
        x,y,w,g=recurrent.examples([d])
        if ids&g:raise ValueError('New learning tapes must be independently assigned')
        ids|=g;counts,lessons=teaching_counts(d);has=int(counts.get('actual_teacher_used_earned_powered',0))>0
        update=ROOT/f'{stage}-update.json'
        target=ROOT/f'{stage}-readout.npz';stats=ROOT/f'{stage}-stats.npz'
        if has and len(x):
            d_gram,d_rhs=narrower.stats(x,y,w);a+=d_gram;b+=d_rhs
            coefficients=np.linalg.solve(a,b)
            if target.exists():
                with np.load(target) as m:
                    if not np.allclose(m['coef'],coefficients,atol=1e-10,rtol=0):
                        raise ValueError('Inherited acting file no longer matches acquired real equations')
                with np.load(stats) as v:
                    if not np.array_equal(v['gram'],a) or not np.array_equal(v['rhs'],b):
                        raise ValueError('Carried sufficient statistics changed')
            else:
                np.savez_compressed(target,coef=coefficients);np.savez_compressed(stats,gram=a,rhs=b)
            count=len(x)
        else:
            count=0;target=cur
        item=dict(stage=stage,training_tape=_hash(fp),before=_hash(cur),after=_hash(target),
                  in_path=str(cur),out_path=str(target),teacher_authority=counts,actual_history=lessons,
                  actual_paid_label_rows=len(x),added_rows=count,scores=[[r['score']['learner'],r['score']['opponent']] for r in d['rows']],
                  stop=not count,actual_episode_cpu_s=sum(r['runtime_cpu_s'] for r in d['rows']))
        if update.exists() and _read(update)!=item:raise ValueError('Previously saved training work no longer exact')
        if not update.exists():_write(update,item)
        count_old=total;total+=count;cur=Path(item['out_path']);history.append(dict(item,labels_prior=count_old,labels_after=total))
        finish=dict(protocol_sha256=_hash(PLAN),full_course=len(history)==len(BLOCKS) and not item['stop'],
                    actual_points=sum(len(v['scores']) for v in history),endpoint=str(cur),endpoint_sha256=_hash(cur),blocks=history,
                    worker_current_cpu_s=process_time()-start, stopped_no_paid_teaching=item['stop'])
        _write(COURSE,finish)
        print('TT427 acquired',stage,'own',sum(v[0] for v in item['scores']),'actual',counts,'added',count,'totals',total,flush=True)
        if item['stop']:break
    return finish


def exam(stage,role):
    if role=='entry':m=ENTRY
    else:
        d=_read(COURSE)
        if d['protocol_sha256']!=_hash(PLAN) or _hash(Path(d['endpoint']))!=d['endpoint_sha256']:
            raise ValueError('No truthful carried readout')
        if not d['full_course']:
            raise ValueError('No full acquired broad course to assess')
        m=Path(d['endpoint'])
    return process(stage,role,m)


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__);ap.add_argument('cmd',choices=('seal','train','broad-entry','broad-final','narrow-entry','narrow-final'))
    s=ap.parse_args().cmd
    if s=='seal':seal()
    elif s=='train':train()
    else:exam(*s.split('-'))
