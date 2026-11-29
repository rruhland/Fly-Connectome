"""Remove only an expired unpaid preparation root at a public bounce transition."""
import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt184_9971_diagnostic as attribution
from . import tt184_basin_play as audit
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt39_carry_joints import Carried
from .tt116_validate_memory import read_bank
from .tt125_first_three import previous_states
from .tt120_native_continuation import ContinuePlayer
from .tt49_cumulative_memory import load_rows

ROOT=Path('artifacts/tt188_stale_warm')
PLAN=ROOT/'protocol.json'
SHADOW=ROOT/'exact-shadow.json'
LIVE=ROOT/'physical.json.gz'
REPLAY=ROOT/'exact-physical-audit.json'
mpc=audit.mpc


class Stop(Exception):
    pass


def seal():
    case,new,ready,card,old=attribution.origin()
    info=_read(attribution.OUT)
    src=Path(case['source'])
    weights=src.with_name('live-72.npz')
    next_bank=src.with_name('live-84.json.gz')
    refs=[src,weights,next_bank,next_bank.with_suffix('').with_suffix('.npz'),attribution.OUT,
          attribution.TAPES,attribution.REPLAY,mpc.BANK,audit.setup.course.OPTIC,
          audit.setup.course.PRACTICE,audit.season.fresh.RISK]
    packet=dict(case=case,ready=ready,card=card,tick=info['first_different_action_tick'],
        received_bank=info['historical_history']['point_at_cut'],sources={str(p):_hash(p) for p in refs},
        intervention='Discard the warm proposal only if its source was a pre-bounce unpaid preparation, '
                     'its commitment already expired, the current receive is valid, and the public engine bounce '
                     'flag changes false to true on this observation. Keep the same starting random state and joint/sensor '
                     'history. Record any consequent budget reallocation. In the physical branch the next replan '
                     'starts from the factual search post-RNG so this first altered search cannot churn future random state.',
        gate='First reproduce every issued closed-loop historical command and official search note through the fork. '
             'No held releases are run on the basis of a changed proposal or a native touch. Require the legal near '
             'return and the untouched powered far reply actually bouncing on the near half, with exact common physical '
             'incoming and CAD clearance. No oracle input in the admission or motor policy.')
    ROOT.mkdir(exist_ok=True,parents=True)
    if PLAN.exists() and _read(PLAN)!=packet:raise ValueError('Changed assigned causal comparison')
    if not PLAN.exists():_write(PLAN,packet)
    return packet,old


def initial(plan):
    case=plan['case'];src=Path(case['source']);d=_read(src)
    doc=src.with_name('live-84.json.gz')
    with np.load(src.with_name('live-72.npz')) as f:
        first=read_bank(f); serial=int(f['serial'])
    i=case['game']-72
    last=load_rows(doc)
    seq=previous_states(first,last,d['rows'][72:84],serial)
    memory=next(v for j,v in enumerate(seq) if j==i)
    return memory,serial+i,{c['id'] for c in d['cards']}


def nphash(v):
    x=np.ascontiguousarray(v,dtype=np.float64)
    return sha256(x.tobytes()).hexdigest()


def compare_batches(a,b):
    pairs=[]
    for j,(p,q) in enumerate(zip(a,b)):
        common=sum((Counter(p['paths'])&Counter(q['paths'])).values())
        pairs.append(dict(batch=j,purpose=p['mode'],ordinary=len(p['paths']),drop=len(q['paths']),
                          identical_candidates=common,
                          kept_same_slot=sum(x==y for x,y in zip(p['paths'],q['paths']))))
    return pairs


class AuditPlayer(ContinuePlayer):
    def begin(self):
        super().begin()
        self.recent_before=False
        self.result=None

    def search(self,tick,x,q,ref,base):
        branch=self.branch
        if tick!=self.plan['tick']:
            return super().search(tick,x,q,ref,base)
        if self.result is not None:
            raise ValueError('Multiple searches at the assigned fork')
        prior=self.notes[-1]
        elapsed=tick-self.tick
        active=(self.best is not None and prior['tick']==self.tick and
                prior.get('prepare') is not None and prior.get('chosen') is None and
                not prior['bounced'] and elapsed>=self.lease and elapsed<mpc.HORIZON-1 and
                not self.recent_before and self.engine.bounced)
        if not active:
            raise ValueError('The archived expired unpaid preparation is not removable from public context')
        if self.priors.digest()!=self.plan['received_bank']:
            raise ValueError('Wrong exact historical bank through seven paid strokes')
        clock=(self.tick,self.lease)
        best=self.best
        rng=deepcopy(self.rng.bit_generator.state)
        notes=self.notes.copy()
        reranks=getattr(self,'reranks',[]).copy()
        stats=self.diag.copy()
        def signal():
            return dict(tick=self.tick,lease=self.lease,plan=None if self.best is None else self.best.tolist(),
                        choice=self.notes[-1],native_logical_budget=int(self.diag['native_candidates']-stats['native_candidates']),
                        terminal_rng=digest_json(self.rng.bit_generator.state))

        def sample(label):
            ledger=[];trial=self.trial
            def count(goals,*,long=False,traces=False):
                ledger.append(dict(mode='long' if long else ('prior' if traces else 'short'),
                                   paths=[nphash(g) for g in goals]))
                return trial(goals,long=long,traces=traces)
            with patch.object(self,'trial',count):
                super(AuditPlayer,self).search(tick,x,q,ref,base)
            trace=signal()
            trace.update(name=label,batches=ledger)
            return trace

        stock=sample('stock')
        old_note=next(s for s in self.old['searches'] if s['tick']==tick)
        if digest_json(stock['choice'])!=digest_json(old_note):
            raise ValueError('Baseline cannot reproduce exact historical t736 search note')
        terminal_rng=deepcopy(self.rng.bit_generator.state)
        self.result=dict(tick=tick,public=np.asarray(x).tolist(),own_q=q.tolist(),ref=ref.tolist(),
                         previously_bounced=self.recent_before,observed_bounce=self.engine.bounced,
                         previous_choice=prior,previous_lease=clock[1],previous_age=elapsed,
                         bank=self.priors.digest(),rng_before=digest_json(rng),stock=stock)
        if branch=='original':
            return
        self.best=None
        self.tick,self.lease=clock
        self.rng.bit_generator.state=deepcopy(rng)
        self.notes[:]=notes
        self.diag.clear(); self.diag.update(stats)
        if hasattr(self,'reranks'):self.reranks[:]=reranks
        dropped=sample('remove-warm')
        self.result.update(ablated=dropped,unchanged=compare_batches(stock['batches'],dropped['batches']),
                           subsequent_rng_restored=stock['terminal_rng'])
        self.rng.bit_generator.state=terminal_rng

    def step(self,tick,eye,x,q,reference,base):
        self.recent_before=self.engine.bounced
        result=super().step(tick,eye,x,q,reference,base)
        stride,lo,hi=self.authority
        sent=np.clip((np.clip(result,lo,hi)-reference)/stride,-.8,.8)
        clock=self.plan['tick']
        self.issued.append(sent.tolist())
        if tick<clock or tick==clock and self.branch=='original':
            if not np.array_equal(sent,self.old['actions'][tick]):
                residual=float(np.max(abs(sent-self.old['actions'][tick])))
                raise ValueError(f'Factual public-to-native command changed at {tick}: L-infinity {residual:.9g}')
        if tick==clock:
            if self.result is None:raise ValueError('Causal bounce did not enter normal replan')
            self.result.update(sent=sent.tolist(),archived=self.old['actions'][tick],
                               common_prefix_actions=digest_json(self.issued[:tick]))
            if self.branch!='physical':
                raise Stop()
        return result


def one(arena,res,plan,old,role,bank,serial,held):
    raw=mpc.DeepField
    with np.load(mpc.BANK) as f:raw=raw(f,'local')
    ranked=audit.season.fresh.shot.Coverage(_read(audit.season.fresh.RISK))
    with patch.object(mpc,'Fragments',lambda b,e:Carried(b,e,practice=[audit.setup.course.PRACTICE],held=held)):
        actor=AuditPlayer(mpc.BANK,raw,coverage=ranked,variant='elastic',budget=28)
    actor.branch=role
    actor.plan=plan;actor.old=old;actor.issued=[]
    actor.authority=res[2:]
    actor.priors.online.extend(bank)
    actor.serial=serial
    if actor.priors.digest()!=old['memory']['before']:
        raise ValueError('Starting motor fingerprint differs')
    guard=audit.GripClearance(arena.model,stock=True)
    orig=arena.exchange
    prefix=[]
    exchanges=0
    end={}
    k=plan['case']['leg']
    def exchange(u,v):
        nonlocal exchanges
        if exchanges==plan['tick']:
            prefix.extend(arena.events)
            audit.guarded(arena,guard)
        out=orig(u,v)
        exchanges+=1
        if role=='physical' and exchanges>plan['tick']:
            if arena.clearance_result()['penetration_samples']:
                raise ValueError('Altered real path penetrated stock CAD')
            if (arena.rival_returns>=k+2 or out[2] or out[3]):
                end['finished']=True
                # Preserve the allocator receipt and full actual controls up to the opponent answer.
                raise Stop()
        return out
    try:
        with patch.object(arena,'exchange',exchange):
            try:
                _=mpc.play(arena,*res,plan['ready'],plan['card'],old['shot'],raw,actor,
                           audit.setup.course.OPTIC,'live',240)
            except Stop:
                pass
        if actor.result is None:raise ValueError('Exact diagnostic did not reach receipt')
        clock=plan['tick']
        shared=prefix if role=='physical' else arena.events
        past=[e for e in old['events'] if e['step']<=clock]
        if digest_json(shared)!=digest_json(past):
            raise ValueError('Compared public actuator proof did not reissue the physical history')
        r=dict(role=role,receipt=actor.result,exact_prefix_sha256=digest_json(shared),common_control_ticks=clock)
        if role=='physical':
            dsp=arena.point_placements()['delivered']
            if len(dsp)<=k or any(digest_json(dsp[k][i])!=digest_json(old['placements']['delivered'][k][i])
                                  for i in ('far_contact','near_bounce')):
                raise ValueError('Native received shot did not remain unchanged')
            legal=bool(dsp[k]['near_landed'])
            actual_answer=dsp[k+1] if legal and len(dsp)>k+1 else None
            r.update(actions=actor.issued,events=arena.events,placements=arena.point_placements(),
                     native_legal=legal,actual_partner_answer=actual_answer,clearance=arena.clearance_result(),
                     referee=audit.audit(arena.events,opening_side=1),finished=end.get('finished',False))
        return r
    finally:
        actor.close()


def run(role):
    plan,old=seal()
    start=process_time()
    bank,serial,held=initial(plan)
    if role=='physical':
        if not SHADOW.exists():raise ValueError('Require exact historical and ablated shadow')
        prev=_read(SHADOW)
        if prev['plan']!=_hash(PLAN) or not prev['changed_action_or_plan']:
            raise ValueError('No validated mechanistic effect to test physically')
    with audit.setup.enabled(),mpc.centered(plan['ready']):
        arena=mpc.arena()
        res=mpc.resources(arena)
        try:
            if role=='shadow':
                a=one(arena,res,plan,old,'original',bank,serial,held)
                b=one(arena,res,plan,old,'drop-shadow',bank,serial,held)
                if a['receipt']['stock']!=b['receipt']['stock']:
                    raise ValueError('The two nominal candidate packets differ before the removal')
                v=b['receipt']
                changed=v['sent']!=v['archived'] or v['stock']['plan']!=v['ablated']['plan']
                _write(SHADOW,dict(plan=_hash(PLAN),baseline=a,proposal=b,changed_action_or_plan=changed,
                                   cpu_s=process_time()-start))
                print('Exact stock replay at',v['tick'],'changed action or plan:',changed,
                      'retained budget lineage',v['unchanged'],flush=True)
            else:
                r=one(arena,res,plan,old,role,bank,serial,held)
                if prev['proposal']['receipt']!=r['receipt']:
                    raise ValueError('Actual ablation did not start with the approved public shadow')
                _write(LIVE,dict(plan=_hash(PLAN),shadow=_hash(SHADOW),r=r,cpu_s=process_time()-start))
                print('Native legally paid',r['native_legal'],'actually answered',bool(r['actual_partner_answer']),flush=True)
        finally:
            res[0].close()
            arena.close()


def verify():
    plan,old=seal()
    physical=_read(LIVE)
    if physical['plan']!=_hash(PLAN) or physical['shadow']!=_hash(SHADOW):
        raise ValueError('Physical audit no longer matches the sealed shadow')
    k=plan['case']['leg'];clock=plan['tick']
    won=physical['r'];out={}
    with audit.setup.enabled(),mpc.centered(plan['ready']):
        a=mpc.arena(width=64,height=48)
        try:
            cad=audit.GripClearance(a.model,stock=True)
            for typ,v in [('factual',old),('dropped',won)]:
                a.launch(old['shot'],card=plan['card']);a.partner.reset(seed=plan['card']['seed'])
                hits=[]
                with audit.physical_contacts(a,hits):
                    for i,u in enumerate(v['actions']):
                        if i==clock:audit.guarded(a,cad)
                        a.exchange(u,mpc.FAR_COMMAND)
                if a.clearance_result()['penetration_samples'] or digest_json(a.events)!=digest_json(v['events']):
                    raise ValueError('Independent physical event or CAD replay failed')
                d=a.point_placements()['delivered'];offer=d[k]
                when=offer['near_contact']
                contact=next((v for v in hits if when and v['side']==1 and v['time_s']==when['time']),None)
                depart=next((v for v in a.events if when and v['time']>when['time'] and
                             v['kind']=='separation' and v['collider']=='learner_racket'),None)
                out[typ]=dict(far=offer['far_contact'],bounce=offer['near_bounce'],face=contact,
                    scored=offer['near_landed'],actual_far_answer=d[k+1]['near_bounce'] if len(d)>k+1 else None,
                    departure=depart,terminal=a.events[-1],clearance=a.clearance_result())
            for field in ('far','bounce'):
                if digest_json(out['factual'][field])!=digest_json(out['dropped'][field]):
                    raise ValueError('The physical matched incoming secretly changed')
        finally:a.close()
    _write(REPLAY,dict(source=_hash(LIVE),baseline_sha256=_hash(attribution.TAPES),comparison=out))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('seal','shadow','physical','verify'))
    mode=p.parse_args().stage
    if mode=='seal':seal()
    elif mode=='verify':verify()
    else:run(mode)
