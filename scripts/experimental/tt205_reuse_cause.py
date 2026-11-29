"""Causal opening-label ablation on both independently verified TT198 rescues."""
import argparse
from collections import Counter
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt198_reused_motion_credit as source
from . import tt194_within_rally as physical
from . import tt178_sampling_churn as lineage
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt37_opponent import draw
from .tt49_cumulative_memory import load_rows
from .tt125_first_three import previous_states

ROOT=Path('artifacts/tt205_reuse_cause')
PLAN=ROOT/'protocol.json'
OUT=ROOT/'paired-openings.json.gz'
REPORT=ROOT/'comparison.json'
IDS=(2789,7932)
LIVE=source.ROOT/'live.json.gz'
ORD=source.course.ROOT/'live-24.json.gz'
CARRY=source.course.START
MID=source.ROOT/'live-12.json.gz'
TT=source.course.campaign.stream.learner
course,season=TT.course,TT.season
mpc=course.mpc


class Finished(Exception):
    pass


def label_catalog(doc,index):
    """Bind chronological credits to actual played releases and payoff clocks."""
    history=[]
    for i,(r,c) in enumerate(zip(doc['rows'][:index],doc['cards'][:index],strict=True)):
        legal=physical.legal_own(r['events'])
        for note in r['searches']:
            if 'reuse_outcome' not in note:continue
            outcome=note['reuse_outcome']
            place=next(((j+1,e) for j,e in enumerate(legal) if e['step']>note['tick']),None)                 if outcome['paid'] else None
            if outcome['paid'] and place is None:
                raise ValueError('A labeled reused motion lacks its actual legal return')
            history.append(dict(record=len(history),practice_slot=i+1,release=c['id'],own_legal=r['score']['learner'],
                issued_tick=note['tick'],credit_return=None if place is None else place[0],
                credit_step=r['events'][-1]['step'] if place is None else place[1]['step'],**outcome))
    if [[x[k] for k in ('motion','query','paid')] for x in history]!=[
        [x[k] for k in ('motion','query','paid')] for x in source.examples(doc['rows'][:index])]:
        raise ValueError('Chronological reuse labels do not match actual worker')
    return history[-source.CAPACITY:]


def seal():
    lived,ordinary=_read(LIVE),_read(ORD)
    cards=_read(source.PLAN)['practice']
    witnesses=_read(source.ROOT/'verified-rescues.json')
    if lived['cards']!=cards or ordinary['cards'][:len(cards)]!=cards or len(lived['rows'])!=len(cards):
        raise ValueError('Wrong original sequence')
    archived={v['id']:v for v in witnesses['games']}
    if set(archived)!=set(IDS) or not witnesses['confirmed_answered_rescue']:
        raise ValueError('Original opening rescues were not independently qualified')
    paths=[source.PLAN,LIVE,ORD,CARRY,MID,mpc.BANK,course.OPTIC,course.PRACTICE,season.fresh.RISK,
           source.ROOT/'verified-rescues.json',*[physical.weights(p) for p in (LIVE,ORD,CARRY,MID)]]
    assignments=[]
    for i,c in enumerate(cards):
        j=c['id']
        if j not in IDS:continue
        a,b=lived['rows'][i],ordinary['rows'][i]
        u,v=(r['placements']['delivered'][0] for r in (a,b))
        if not (u['near_landed'] and not v['near_landed'] and a['placements']['delivered'][1]['near_bounce'])            or any(u[k]!=v[k] for k in ('far_contact','near_bounce')):
            raise ValueError('Historical opening is not the verified identical-ball rescue')
        ans=a['placements']['delivered'][1]['near_bounce']['step']
        label=label_catalog(lived,i)
        for k,v in archived[j]['witnesses'].items():
            f=source.ROOT/v['result']
            if _hash(f)!=v['sha256']:raise ValueError('Prior independent witness changed')
            paths.append(f)
        assignments.append(dict(index=i,card=c,learned_bank=a['memory']['before'],ordinary_bank=b['memory']['before'],
                      initial_labels=len(label),labels_sha256=digest_json(label),
                      original_answer_step=ans,original_matched_receive_sha256=digest_json([u['far_contact'],u['near_bounce']])))
    if [v['card']['id'] for v in assignments]!=list(IDS):
        raise ValueError('Original roster changed')
    p=dict(schema='tt205-terminal-opening-reuse-label-cause-v1',files={str(f):_hash(f) for f in paths},cases=assignments,
           boundary='Same actual TT198 entrance motor bank, stored reuse contexts and chronological exposure, beginning '
                    'RNG, public optical/encoder stream, native draw and search budget. Only read access to old outcome '
                    'labels is masked in the control. Both still acquire the first positive lesson normally. Stop at a '
                    'genuine native far legal bounce answering the new first return, or natural point end.',
           scope='First reproduce the full archived active prefix and useful answer. Identify actually weighted past '
                 'labels and rooted/issued trajectories. If masking changes native pay, then test only bounded '
                 'mechanistically implicated short histories on the same opening. If it does not, report that the '
                 'immediate outcome readout was not necessary; distinguish carried motor experience, not prove '
                 'individual origin by chronology alone.')
    ROOT.mkdir(exist_ok=True,parents=True)
    if PLAN.exists() and _read(PLAN)!=p:raise ValueError('Changed causal sample')
    if not PLAN.exists():_write(PLAN,p)
    return p


def starting(plan):
    doc=_read(LIVE)
    before=load_rows(MID)
    after=load_rows(LIVE)
    with np.load(physical.weights(MID)) as f:serial=int(f['serial'])
    cfg={}
    for i,bank in enumerate(previous_states(before,after,doc['rows'][12:],serial),12):
        spec=next((z for z in plan['cases'] if z['index']==i),None)
        if spec is None:continue
        labels=label_catalog(doc,i)
        if digest_json(labels)!=spec['labels_sha256']:
            raise ValueError('Labels changed')
        cfg[i]=(doc['rows'][i],serial+i-12,bank,labels)
    return doc,cfg


class LabelView(source.Uses):
    """All true histories are stored, but a selected subset may be readable."""

    def restrict(self,indices,labels,invert=()):
        self.base_labels=labels
        self.allowed=None if indices is None else set(indices)
        self.looks=[]
        self.inverted=set(invert)

    def available(self):
        old=min(len(self.history),len(self.base_labels))
        return [(j,(v[0],v[1],not v[2]) if j<old and self.base_labels[j]['record'] in self.inverted else v)
                for j,v in enumerate(self.history) if self.allowed is None or j>=old or
                self.base_labels[j]['record'] in self.allowed]

    def labeled_history(self):
        return [v for _,v in self.available()]

    def select(self,candidates,key,limit):
        chosen,ids=super().select(candidates,key,limit)
        active=[]
        for j,(motion,ctx,paid) in self.available():
            if motion not in ids[2:]:continue
            dist=float(np.linalg.norm(key-ctx))
            if dist>2.5:continue
            w=float(np.exp(-.5*(dist/1.25)**2)*(1 if paid else -2))
            active.append(dict(record=self.base_labels[j]['record'] if j<len(self.base_labels) else None,
                               candidate=ids.index(motion),motion=motion,distance=dist,weight=w,paid=paid))
        def stamp(m):
            return source.signature(m[0])
        self.looks.append(dict(ranked_candidates=[stamp(m) for m in candidates],
                 admitted_indices=[int(i) for i in chosen],limit=limit,weighted_records=active,
                 base_indices=list(range(min(len(candidates),limit))),
                 admitted=[stamp(candidates[i]) for i in chosen]))
        return chosen,ids


class AuditPlayer(source.Player):
    table=LabelView


class MotionLineage(lineage.NoiseLineage):
    def on_event(self,frame,event,arg):
        out=super().on_event(frame,event,arg)
        if event=='return' and self.trace:
            env=frame.f_locals
            t=env['tick']
            last=self.trace[-1]
            if self.actor.notes and self.actor.notes[-1]['tick']==t:
                p=self.actor.notes[-1]
                last['prepared_index']=int(env['chosen']) if p.get('prepare') and 'chosen' in env else None
                last['actual_nominal_note']=dict(p)
        return out


def play(a,res,raw,ready,spec,cfg,mask,invert=()):
    factual,serial,bank,labels=cfg
    held={c['id'] for c in _read(source.PLAN)['practice']}
    c=spec['card']
    rank=season.fresh.shot.Coverage(_read(season.fresh.RISK))
    with patch.object(mpc,'Fragments',lambda f,e:physical.Carried(f,e,practice=[course.PRACTICE],held=held)):
        player=AuditPlayer(mpc.BANK,raw,coverage=rank,variant='elastic',budget=28,prior_examples=labels)
    player.uses.restrict(mask,labels,invert)
    player.priors.online.clear()
    player.priors.online.extend(bank)
    player.serial=serial
    before=player.priors.digest()
    if before!=spec['learned_bank']:raise ValueError('Different exact TT198 entrance motor bank')
    observer=MotionLineage(player,'tt205',serial+1)
    clear=physical.GripClearance(a.model,stock=True)
    actions=[];clocks=[]
    old=a.exchange;original=player.search
    learned=False;done=False
    def search(t,*args):
        tracer=sys.gettrace()
        gen=lineage.GeneratorReceipt(player.rng)
        start=digest_json(gen.bit_generator.state)
        player.rng=gen
        try:
            sys.settrace(observer.outer)
            return original(t,*args)
        finally:
            sys.settrace(tracer)
            player.rng=gen.real
            clocks.append(dict(tick=t,rng_before=start,rng_after=digest_json(gen.bit_generator.state),
                    calls=dict(Counter(x[0] for x in gen.draws))))
    def exchange(u,far):
        nonlocal learned,done
        if not actions:physical.guarded(a,clear)
        actions.append(np.asarray(u).tolist())
        info=old(u,far)
        if a.clearance_result()['penetration_samples']:
            raise ValueError('Physical suffix violates CAD clearance')
        learned=a.rival_returns>=2 and a.legal_returns>=2
        if learned:
            done=True
            raise Finished()
        done=bool(info[2] or info[3])
        return info

    try:
        with patch.object(a,'exchange',exchange),patch.object(player,'search',search),              patch.object(player.priors,'priors',observer.retrieval):
            try:
                mpc.play(a,*res,ready,c,factual['shot'],raw,player,course.OPTIC,'live',240)
            except Finished:
                pass
        offers=a.point_placements()
        if not offers['delivered'] or not done:raise ValueError('Unresolved native opening')
        events=list(a.events)
        score=physical.audit(events,opening_side=1)
        own=offers['delivered'][0]
        saved=[p for p in factual['events'] if p['step']<=len(actions)]
        for j,r in enumerate(offers['requested']):
            p,mode=draw(c,j,'random',None)
            if r['target']!=list(p) or r['draw']!=mode:raise ValueError('Native opponent did not use original target draw')
        same=spec['original_matched_receive_sha256']==digest_json([own['far_contact'],own['near_bounce']])
        if not same:raise ValueError('Native label intervention changed original matched opening')
        if mask is None:
            notes=[x for x in factual['searches'] if x['tick']<len(actions)]
            if actions!=factual['actions'][:len(actions)] or digest_json(events)!=digest_json(saved) or                digest_json(player.notes)!=digest_json(notes) or len(actions)!=spec['original_answer_step'] or not learned:
                raise ValueError('Full label policy did not reproduce exact original action, search and answer')
        if len(observer.trace)!=len(player.uses.looks):
            raise ValueError('Incomplete lineage or labels at nominal search clock')
        first_legal=next((ev['step'] for ev in physical.legal_own(events)),None)
        for obs,view in zip(observer.trace,player.uses.looks,strict=True):
            at=obs['tick']
            view.update(tick=at,before_first_legal=first_legal is None or at<first_legal)
            obs['issued_normalized_rate']=actions[at]
        return dict(mask=mask,inverted=list(invert),retained_actual_contexts=len(labels),motor_bank=before,
                    rng=clocks,searches=observer.trace,slates=player.uses.looks,
                    issued=actions,native_events=events,native_score=score,
                    own_result=bool(own['near_landed']),actual_answer=offers['delivered'][1]['near_bounce'] if learned else None,
                    placements=offers,clearance=a.clearance_result())
    finally:player.close()


def run():
    plan=seal();doc,cfg=starting(plan)
    out=_read(OUT) if OUT.exists() else dict(plan=_hash(PLAN),records=[],cpu_s=0.)
    if out['plan']!=_hash(PLAN):raise ValueError('Changed label assay')
    time,old=process_time(),out['cpu_s']
    with np.load(mpc.BANK) as z:raw=mpc.DeepField(z,'local')
    with physical.enabled(),mpc.centered(doc['ready']):
        a=mpc.arena();r=mpc.resources(a)
        try:
            for spec in plan['cases'][len(out['records']):]:
                obj=cfg[spec['index']]
                true=play(a,r,raw,doc['ready'],spec,obj,None)
                hidden=play(a,r,raw,doc['ready'],spec,obj,[])
                if true['rng'][0]['rng_before']!=hidden['rng'][0]['rng_before']:
                    raise ValueError('Changed RNG before first audited candidate slate')
                out['records'].append(dict(spec=spec,labels=obj[3],full=true,blocked=hidden))
                out.update(cpu_s=old+process_time()-time,complete=len(out['records'])==len(plan['cases']))
                _write(OUT,out)
                print(spec['card']['id'],'native',[b['own_result'] for b in (true,hidden)],
                      'actual far answer',[bool(b['actual_answer']) for b in (true,hidden)],
                      'command-identical',true['issued']==hidden['issued'],flush=True)
        finally:r[0].close();a.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('seal','run'))
    {'seal':seal,'run':run}[p.parse_args().stage]()
