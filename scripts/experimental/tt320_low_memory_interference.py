"""Isolate eviction and new-credit interference on the two known TT314 losses."""
from argparse import ArgumentParser, Namespace
from collections import deque
from itertools import groupby
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from . import tt279_wing_memory_cause as prior
from . import tt314_low_course as right, tt317_left_learning as left
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt4_transfer_trial import _hash, _read, _write
from .tt49_cumulative_memory import identical, load_rows
from .tt153_memory_factorial import signature
from .tt258_matched_receives import arrival

ROOT=Path('artifacts/tt320_low_memory_interference')
PLAN=ROOT/'protocol.json'
RESULT=ROOT/'factorization.json'
GAME,COURSE,MP=right.game.GAME,right.game.COURSE,right.game.MP
WEIGHTS=right.game.weights
SOURCE={'before':right.SOURCE,'after':right.tape('live')}
CAP=3
POINTS={2985:{k:right.tape('held-'+k) for k in SOURCE},
        3129:{k:left.ROOT/(k+'.json.gz') for k in SOURCE}}
ROLES=('before','after','append','evict')


def row_for(path,i):
    d=_read(path)
    index=next(k for k,c in enumerate(d['cards']) if c['id']==i)
    return d['cards'][index],d['rows'][index]


def first_change(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if np.asarray(x).tobytes()!=np.asarray(y).tobytes()),None)


def bank(rows,serial):
    return prior.frozen(rows,serial)


def row_equal(a,b):
    return identical(a,b) and a[0].tobytes()==b[0].tobytes() and a[1].tobytes()==b[1].tobytes()


def split():
    old,new=(load_rows(SOURCE[k]) for k in SOURCE)
    start,final=(_read(SOURCE[k]) for k in SOURCE)
    with np.load(WEIGHTS(SOURCE['before'])) as f,np.load(WEIGHTS(SOURCE['after'])) as g:
        s0,s1=int(f['serial']),int(g['serial'])
    n_by_point=[r['planner'].get('credited_fragments',0) for r in final['rows']]
    n=sum(n_by_point)
    if (s1-s0!=right.N or len(final['rows'])!=right.N or len(old)!=768 or len(new)!=768 or
            final['carry_sha256']!=_hash(SOURCE['before']) or not 0<n<768):
        raise ValueError('The two authentic endpoints are not the assigned FIFO course')
    if not all(row_equal(a,b) for a,b in zip(old[n:],new[:-n],strict=True)):
        raise ValueError('No unchanged chronological overlap')
    observed=deque(old,maxlen=768);cursor=0;earned=new[-n:]
    original=bank(old,s0).priors.digest()
    if original!=start['rows'][-1]['memory']['after']:
        raise ValueError('Wrong entrance')
    for j,(r,count) in enumerate(zip(final['rows'],n_by_point,strict=True),1):
        if bank(observed,s0+j-1).priors.digest()!=r['memory']['before']:
            raise ValueError(f'Wrong genuine entrance at practice {j}')
        fragment=earned[cursor:cursor+count]
        tags=[v[2] for v in fragment]
        if tags!=sorted(tags) or any(tag[:2]!=('live',s0+j) or not 1<=tag[2]<=r['score']['learner'] for tag in tags):
            raise ValueError('Rows not credited to a verified genuine payment')
        observed.extend(fragment)
        cursor+=count
        if bank(observed,s0+j).priors.digest()!=r['memory']['after']:
            raise ValueError(f'Wrong genuine exit at practice {j}')
    if cursor!=n or not all(row_equal(a,b) for a,b in zip(observed,new,strict=True)):
        raise ValueError('Factual reconstruction failed')
    populations=dict(before=['evicted']*n+['retained']*(768-n),after=['retained']*(768-n)+['earned']*n,
                     append=['evicted']*n+['retained']*(768-n)+['earned']*n,evict=['retained']*(768-n))
    return dict(before=old,after=new,append=old+earned,evict=new[:-n]),populations,s0,s1,n_by_point


def first_offer(r):
    p=r['placements']['delivered']
    if not p or p[0]['leg']!=0:
        raise ValueError('No legal first far offer')
    return p[0]


def seal():
    rows,pops,s0,s1,counts=split()
    p314, p317=_read(right.HELD_PLAN),_read(left.PLAN)
    assignment=[]
    for i,paths in POINTS.items():
        cb,b=row_for(paths['before'],i);ca,a=row_for(paths['after'],i)
        q=p314 if i==2985 else p317
        f0,f1=first_offer(b),first_offer(a)
        h=arrival(b['events'],f0)
        if (cb!=ca or cb not in q['assessment'] or b['shot']!=a['shot'] or b['shot']!=q['shots'][str(i)]
                or h!=arrival(a['events'],f1) or not f0['near_landed'] or f1['near_landed']
                or not b['placements']['delivered'][1] or b['placements']['delivered'][1]['leg']!=1):
            raise ValueError('Assignment is not the same known original paid opening then exact loss')
        assignment.append(dict(id=i,card=cb,shot=b['shot'],sources={k:str(v) for k,v in paths.items()},
                               incoming=h,archived_first_change=first_change(b['actions'],a['actions'])))
    paths=[right.HELD_PLAN,left.PLAN,right.PLAN,*SOURCE.values(),*(WEIGHTS(f) for f in SOURCE.values()),
           *(f for v in POINTS.values() for f in v.values()),MP.BANK,COURSE.OPTIC,
           *right.game.opponent.OFFER_SOURCES,right.game.opponent.ATLAS,right.game.opponent.ROUTES,
           Path(MP.__file__),Path(GAME.__file__),Path(prior.__file__),Path(right.commission.__file__),
           Path(left.side.__file__),Path(right.game.opponent.__file__)]
    membership={}
    for role in ROLES:
        s=s0 if role=='before' else s1
        membership[role]=dict(digest=bank(rows[role],s).priors.digest(),serial=s,capacity=len(rows[role]),
                              groups={k:sum(1 for _ in v) for k,v in groupby(pops[role])})
    p=dict(schema='tt320-two-exact-powered-openings-fifo-factorial-v1',cases=assignment,roles=ROLES,cap=CAP,
           inputs={str(f):_hash(f) for f in paths},counts=counts,membership=membership,
           boundary='Follow natural point end or the third genuine alternating legal return. The latter shows '
                    'a legal powered far reply, not the near learner subsequently answering it.',
           interpretation='Known postselected regression diagnoses only. Inspect public candidate ranking and '
                          'chronological bank membership; no physical observer supplies control or credit. '
                          'Retain every failure. No prescreen or favorable repeat.')
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists() and digest_json(_read(PLAN))!=digest_json(p):
        raise ValueError('Fixed factorial inputs, roles or cards changed')
    if not PLAN.exists():
        _write(PLAN,p)
    return p,rows,pops


class Trace(prior.Trace):
    def __init__(self,actor,populations,s0):
        super().__init__(actor,s0)
        self.populations=populations
        for group in self.labels.values():
            for label in group:
                label['population']=populations[label['slot']]
        self.rank_view=None
        self.robust_view=None

    def retrieval(self,x,q,ref,limit):
        selected=super().retrieval(x,q,ref,limit)
        key=MP.query(x,q,ref)
        b=self.actor.priors
        ds,ids=b.tree.query(key,min(len(b.rows),160))
        found=[(float(d),b.rows[i][2],False,int(i),signature(b.rows[i][1])) for d,i in zip(ds,ids,strict=True)]
        found.extend((max(0.,np.linalg.norm(state-key)-.10),tag,True,i,signature(goals))
                     for i,(state,goals,tag) in enumerate(b.online))
        def grouped(order):
            picked=[];seen=set()
            for d,tag,on,i,h in sorted(order,key=lambda v:v[0]):
                if tag in seen:
                    continue
                picked.append(dict(dist=d,tag=list(tag),slot=i,sha256=h,online=on,
                                   population=self.populations[i] if on else 'demo'))
                seen.add(tag)
                if len(picked)==limit+2:
                    break
            return picked
        canonical=grouped(found); reversed_online=grouped(found[:len(ids)]+found[len(ids):][::-1])
        if [(signature(g),on) for g,on in selected]!=[
            (r['sha256'],r['online']) for r in canonical[:len(selected)]]:
            raise ValueError('Read-only query rank cannot reproduce the actual stock retrieval')
        self.rank_view=dict(actual=canonical,returned=len(selected),reversed_online=reversed_online)
        return selected

    def robust_return(self,frame,event,arg):
        if event=='return':
            e=frame.f_locals
            self.robust_view={k:np.asarray(e[k]).tolist() for k in
                              ('rank','quality','agree','risk','support','nominal','i','stock') if k in e}
        return self.robust_return

    def outer(self,frame,event,arg):
        if event=='call' and frame.f_code is self.actor.robust.__func__.__code__:
            return self.robust_return
        if event=='call' and frame.f_code is prior.history.STOCK_MPC.search.__code__:
            self.rank_view=None
            self.robust_view=None
            self.public_query=None
        return super().outer(frame,event,arg)

    def on_event(self,frame,event,arg):
        fn=super().on_event(frame,event,arg)
        if event=='return':
            e=frame.f_locals
            self.trace[-1].update(retrieval_rank=self.rank_view,robust_rank=self.robust_view,
                                  rule={k:np.asarray(e[k]).tolist() for k in
                                        ('anchors','prior_loss','near','loss','valid','rank','possible','best') if k in e})
        return fn


def endpoint(r):
    offers=r['placements']['delivered'];o=first_offer(r)
    terminal=next((e for e in reversed(r['events']) if e['kind'] in ('point','timeout','let')),None)
    return dict(own=r['score']['learner'],far=r['score']['opponent'],hit=o['near_contact'],
                paid=bool(o['near_landed']),paid_bounce=o['near_landed'],
                reply=next((dict(incoming=arrival(r['events'],x),far_contact=x['far_contact'],
                                 near_bounce=x['near_bounce']) for x in offers[1:] if x['leg']==1),None),
                controls=len(r['actions']),terminal=terminal)


def membership(path,role,rows,p):
    if role in SOURCE:
        return SOURCE[role]
    m_data=p['membership'][role];m=bank(rows,m_data['serial'])
    assert m.priors.digest()==m_data['digest']
    f=path/f'{role}-motor.json'
    checksum=COURSE.save(m,WEIGHTS(f))
    _write(f,dict(cards=[],rows=[dict(memory=dict(after=m.priors.digest()))],checkpoint_sha256=checksum))
    return f


def run_case(case,role,rows,populations,p):
    i=case['id']; card=case['card']; output=ROOT/f'{i}-{role}.json.gz'
    if output.exists():
        data=_read(output)
        if data['cards']!=[card] or len(data['rows'])!=1 or data['rows'][0]['tt320']['protocol_sha256']!=_hash(PLAN):
            raise ValueError('Stored diagnostic changed')
        return
    fn=MP.play; restore=COURSE.resume
    state=p['membership'][role]
    bank_s0=p['membership']['before']['serial']
    def shots(path):
        if Path(path)!=right.game.FEEDS:
            raise ValueError('Unexpected stock launch recording')
        return {i:case['shot']}
    def resize(model,path,doc):
        if path==WEIGHTS(source):
            model.priors.online=deque(maxlen=state['capacity'])
        return restore(model,path,doc)
    def play(*a,**kw):
        actor=a[10];native=actor.search
        if type(actor) is not right.game.ContinuePlayer or actor.variant!='elastic':
            raise ValueError('Use normal exact ordinary elastic actor')
        trace=Trace(actor,populations,bank_s0)
        def traced(tick,*values):
            current=sys.gettrace()
            try:
                sys.settrace(trace.outer)
                return native(tick,*values)
            finally:
                sys.settrace(current)
        with patch.object(actor,'search',traced),patch.object(actor.priors,'priors',trace.retrieval):
            r=fn(*a,**kw)
        z=endpoint(r)
        o=first_offer(r)
        if (arrival(r['events'],o)!=case['incoming'] or r['shot']!=case['shot']
                or r['memory']['before']!=state['digest'] or r['memory']['after']!=state['digest']
                or r['score']!=audit(r['events'],opening_side=1)):
            raise ValueError('Physical input, score or frozen membership changed')
        if any(req['portfolio']!=menu(card,j) for j,req in enumerate(r['placements']['requested'])):
            raise ValueError('Changed actual low opening or ordinary reactive follow-up law')
        if role in SOURCE:
            _,original=row_for(Path(case['sources'][role]),i)
            n=len(r['actions']); actual=r['events']; expected=original['events'][:len(actual)]
            diff=first_change(r['actions'],original['actions'])
            e=digest_json(actual)==digest_json(expected)
            deliver=r['placements']['delivered']; known=original['placements']['delivered'][:len(deliver)]
            first=digest_json(deliver[:1])==digest_json(known[:1])
            reply=all(arrival(actual,q)==arrival(original['events'],b)
                      for q,b in zip(deliver[1:],known[1:],strict=True))
            complete=role!='after' or z['terminal'] is not None and len(actual)==len(original['events'])
            if n>len(original['actions']) or diff is not None or not (e and first and reply and complete):
                raise ValueError(f'Read-only diagnostic failed archive: tick={diff}, events={e}, '
                                 f'first_offer={first}, reply={reply}, terminal={complete}')
        if (not z['terminal'] and r['score']['returns']!=CAP) or z['own']>1:
            raise ValueError('Incomplete native first answer')
        r['tt320']=dict(protocol_sha256=_hash(PLAN),role=role,summary=z,trace=trace.trace)
        print(role,i,z['own'],z['far'],z['hit'] is not None,z['reply'] is not None,z['controls'],flush=True)
        return r
    menu=right.commission.menu if i==2985 else left.side.menu
    with TemporaryDirectory(prefix='tt320-low-') as tmp:
        path=Path(tmp);source=membership(path,role,rows,p)
        plan=path/'assignment.json'
        temp=path/'trial.json.gz'
        _write(plan,dict(assessment=[card]))
        args=Namespace(n=1,mode='frozen',deck='assessment',cap=CAP,feeds=right.game.FEEDS,resume=False)
        with (patch.object(GAME,'full',right.game.opponent),patch.object(right.game.opponent,'portfolio',menu),
              patch.object(COURSE,'resume',resize),patch.object(MP,'measured_launches',shots),
              patch.object(MP,'play',play)):
            GAME.evaluate(args,source,plan,temp,'full',right.game.ContinuePlayer)
        _write(output,_read(temp))


def run():
    p,rows,pops=seal()
    for case in p['cases']:
        for role in ROLES:
            run_case(case,role,rows[role],pops[role],p)


def classification(outcomes):
    if not outcomes['before'] or outcomes['after']:
        raise ValueError('Missing original signed regression')
    return {(True,True):'joint interaction required',
            (True,False):'eviction sufficient, addition not sufficient',
            (False,True):'addition sufficient, eviction not sufficient',
            (False,False):'both separately sufficient'}[(outcomes['append'],outcomes['evict'])]


def retrieved(view, alt=False):
    r=view['retrieval_rank']
    if not r:
        return []
    return [v for v in r['reversed_online' if alt else 'actual'][:r['returned']]]


def rank_key(rows):
    return [(v['tag'],v['online'],v['sha256']) for v in rows]


def cut_tie(values,n):
    if len(values)<=n or n<1:
        return False
    a=np.sort(values)
    return bool(np.isfinite(a[n]) and a[n-1]==a[n])


def window(w):
    if not w:
        return None
    retrieved_now=retrieved(w)
    scores=w['rule']
    rank=w['robust_rank']
    return dict(tick=w['tick'],chosen=w['chosen_source'],
                chosen_path=w['lineage'],searched=len(w['candidates']),
                retrieved=retrieved_now,order_tie_changes_retrieval=rank_key(retrieved_now)!=rank_key(retrieved(w,True)),
                next_ranked=w['retrieval_rank']['actual'][len(retrieved_now):] if w['retrieval_rank'] else [],
                issued_preparation=bool(w['lineage'] and not scores.get('valid')),
                accepted_rollout_agreement=w['robust'],nominal_legal_finalists=len(scores.get('valid',[])),
                exact_ties=dict(seed_anchor_boundary=cut_tie(scores.get('prior_loss',[]),6),
                                nominal_finalist_boundary=cut_tie(scores.get('near',[]),8)),
                public_query_sha256=digest_json(w['public']) if w.get('public') else None,
                candidate_set_sha256=digest_json([v['sha256'] for v in w['candidates']]),
                nominal_rank=scores.get('rank',[]),robust_rank=rank)


def compare_pair(a,b):
    fork=first_change(a['actions'],b['actions'])
    trace=[{v['tick']:v for v in r['tt320']['trace']} for r in (a,b)]
    common=[t for t in sorted(set(trace[0])&set(trace[1])) if fork is None or t<=fork]
    def different(t):
        a,b=[w[t] for w in trace]
        return rank_key(retrieved(a))!=rank_key(retrieved(b))
    first_rank=next((t for t in common if different(t)),None)
    def final_choice(w):
        return w['chosen_source'],w['lineage'][0]['sha256'] if w['lineage'] else None
    chosen=next((t for t in common if final_choice(trace[0][t])!=final_choice(trace[1][t])),None)
    if any(trace[0][t]['public']!=trace[1][t]['public'] for t in common):
        raise ValueError('A pre-fork public-query comparison mixed physical inputs')
    def at(t):
        return [window(v.get(t)) for v in trace]
    return dict(first_signed_command_change=fork,exact_common_search_ticks=common,
                first_retrieval_difference=first_rank,first_proposal_source_difference=chosen,
                first_different_rank=at(first_rank),command_window=at(fork),
                same_entire_action_tape=fork is None and len(a['actions'])==len(b['actions']),
                same_entire_native_event_tape=digest_json(a['events'])==digest_json(b['events']),
                any_reversed_insertion_order_changes_selected_retrieval=[
                    any(rank_key(retrieved(t))!=rank_key(retrieved(t,True))
                        for x,t in d.items() if fork is None or x<=fork) for d in trace])


def report():
    p,_,_=seal()
    cases=[]
    for case in p['cases']:
        i=case['id'];tapes={k:ROOT/f'{i}-{k}.json.gz' for k in ROLES}
        raw={k:_read(f)['rows'][0] for k,f in tapes.items()}
        roles={k:r['tt320']['summary'] for k,r in raw.items()}
        i0=compare_pair(raw['before'],raw['after'])
        if i0['first_signed_command_change']!=case['archived_first_change']:
            raise ValueError('Exact endpoint command fork moved')
        cases.append(dict(id=i,physical_incoming=case['incoming'],roles=roles,
                          comparison={k:compare_pair(raw['before'],raw[k]) for k in ROLES[1:]},
                          payment_factor=classification({k:r['paid'] for k,r in roles.items()}),
                          powered_factor=classification({k:bool(r['reply']) for k,r in roles.items()}),
                          tapes={k:_hash(f) for k,f in tapes.items()}))
    _write(RESULT,dict(protocol_sha256=_hash(PLAN),cases=cases))
    for v in cases:
        print(v['id'],v['payment_factor'],v['powered_factor'],
              [(k,w['first_signed_command_change'],w['first_retrieval_difference'])
               for k,w in v['comparison'].items()],flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('seal','run','report'))
    {'seal':seal,'run':run,'report':report}[p.parse_args().stage]()
