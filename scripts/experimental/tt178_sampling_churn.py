"""Read-only audit of exploration randomization across exact common prefixes."""
import argparse
from collections import Counter, defaultdict, deque
from functools import lru_cache
from pathlib import Path
from time import process_time
import sys
from unittest.mock import patch

import numpy as np

from . import tt153_memory_factorial as bank
from . import tt153_memory_trace as lineage
from . import tt147_learning_timescale as clock
from . import tt125_first_three as reconstruct
from . import tt158_continue_short_practice as continuation
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt54_training_speedups import enabled

ROOT=Path('artifacts/tt178_sampling_churn')
PLAN=ROOT/'protocol.json'
OUT=ROOT/'trace.json.gz'
SUMMARY=ROOT/'report.json'
OLD=bank.prior.CONTROLS['fresh']
ASSESS=clock.live.ROOT/'assessment.json.gz'
TEACHER=clock.live.ROOT/'teacher.json.gz'
DATA={
    'append':(OLD,bank.ROOT/'fresh-add-only.json.gz'),
    'evict':(OLD,bank.ROOT/'fresh-evict-only.json.gz'),
    'live-write':(ASSESS,clock.OUT),
    'later-loss':(TEACHER,continuation.OUT),
}
FIXED=(('append',4247),('append',12972),('evict',6239),('live-write',6253),
       ('later-loss',12302),('later-loss',3154))
mpc,course=bank.mpc,bank.course


@lru_cache(maxsize=8)
def load(p):
    return _read(p)


def offer(row,t):
    # Check actual clock relative to the particular physical delivery.
    for p in row['placements']['delivered']:
        mid=p.get('near_contact')
        end=mid['time'] if mid else p['near_bounce']['time']+.42
        if p['far_contact']['time']<=t*mpc.DT<end:
            return p
    return None


def seal():
    cases=[]
    for group,rid in FIXED:
        left,right=(load(p) for p in DATA[group])
        if left['cards']!=right['cards'] or left['ready']!=right['ready']:
            raise ValueError('Physical assignment changed')
        j=next(i for i,r in enumerate(left['cards']) if r['id']==rid)
        a,b=(d['rows'][j] for d in (left,right))
        t=next(i for i,(x,y) in enumerate(zip(a['actions'],b['actions'])) if x!=y)
        o,other=(offer(r,t) for r in (a,b))
        if o is None or other is None or any(o[e]!=other[e] for e in ('far_contact','near_bounce')):
            raise ValueError('First action difference does not belong to an exact shared native offer')
        cases.append(dict(group=group,index=j,release=rid,tick=t,leg=o['leg'],
                          whole_point_own=[v['score']['learner'] for v in (a,b)],
                          exact_offer_paid=[o['near_landed'],other['near_landed']],
                          same_start_bank=a['memory']['before']==b['memory']['before']))
    files={p for z in DATA.values() for p in z}
    for f in (bank.PRE,bank.POST,bank.ROOT/'add-only-bank.json',bank.ROOT/'evict-only-bank.json',
              ASSESS,TEACHER,continuation.OUT,bank.PRE):
        files|={f,bank.weights(f)}
    for f in (TEACHER,continuation.OUT):
        for n in (12,36):
            part=f.with_name(f.name.split('.')[0]+f'-{n}.json.gz')
            files|={part,bank.weights(part)}
        for n in (24,48):
            part=f.with_name(f.name.split('.')[0]+f'-{n}.json.gz')
            files|={part,bank.weights(part)}
    files|={lineage.SOURCE,Path(mpc.__file__),course.PRACTICE,course.OPTIC,mpc.BANK}
    data=dict(schema='tt178-stochastic-lineage-v1',cases=cases,sources={str(p):_hash(p) for p in sorted(files)},
              rule='Only read the exact incoming-aligned first actions that differ. Append-only and eviction '
                   'freeze the differing membership. TT147 pair shares the true point-start motor bank and '
                   'differs only by within-point writes. TT158 first-offer losses read their separately earned '
                   'point-start motor banks, with no same-point writes before the decision. Record every earlier '
                   'RNG transition and full candidate parent/raw draw ancestry over at most the final 16 controls. '
                   'No new controller or target. Stable-noise prototype requires repeatable different selected '
                   'random children from a common exact parent in different releases, or a same-parent literal '
                   'score flip that can be isolated from deterministic candidate ranking. Else stop without a new sampler.')
    ROOT.mkdir(exist_ok=True,parents=True)
    if PLAN.exists() and _read(PLAN)!=data:
        raise ValueError('Changed original diagnostic input file or selection')
    if not PLAN.exists():_write(PLAN,data)
    return data


def weights_state(path):
    with np.load(bank.weights(path)) as f:
        n=int(f['serial'])
    return n,bank.load_rows(path)


def previous_bank(init,file,i):
    d=load(file)
    if file==ASSESS:
        s0,base=weights_state(init)
        _,end=weights_state(file)
        return s0+i,list(reconstruct.previous_states(base,end,d['rows'],s0))[i]
    base_stage=12*(i//12)
    top=base_stage+12
    make=lambda n: file.with_name(file.name.split('.')[0]+f'-{n}.json.gz')
    s0,base=weights_state(init if not base_stage else make(base_stage))
    _,end=weights_state(make(top))
    return s0+(i-base_stage),list(reconstruct.previous_states(base,end,d['rows'][base_stage:top],s0))[i-base_stage]


def start(spec,side):
    groups=spec['group'];idx=spec['index']
    if groups=='append':return weights_state(bank.PRE if side==0 else bank.ROOT/'add-only-bank.json')
    if groups=='evict':return weights_state(bank.PRE if side==0 else bank.ROOT/'evict-only-bank.json')
    if groups=='live-write':return previous_bank(bank.PRE,ASSESS,idx)
    if groups=='later-loss':return previous_bank(bank.PRE if side==0 else bank.POST,DATA[groups][side],idx)
    raise ValueError('Unknown archived contrast')


class GeneratorReceipt:
    def __init__(self,real):
        self.real=real;self.draws=[]
    def uniform(self,*a,**kw):
        v=self.real.uniform(*a,**kw)
        self.draws.append(('uniform',np.asarray(v).tolist()))
        return v
    def normal(self,*a,**kw):
        v=self.real.normal(*a,**kw)
        self.draws.append(('normal',np.asarray(v).tolist()))
        return v
    @property
    def bit_generator(self):
        return self.real.bit_generator


class NoiseLineage(lineage.Lineage):
    def on_event(self,frame,event,arg):
        where=self.markers.get(frame.f_lineno) if event=='line' else None
        super().on_event(frame,event,arg)
        if where not in ('sample','refinement'):
            return self.on_event
        e=frame.f_locals
        k=len(e['goals'])
        draws=self.actor.rng.draws
        if where=='sample':
            if [q[0] for q in draws[-3:]]!=['uniform','uniform','normal']:
                raise ValueError('Changed stock random operator')
            self.ancestry[k].update(draw_ordinals=list(range(len(draws)-3,len(draws))),raw=draws[-3:],
                                    effective_parent=bank.signature(e['anchor']))
        else:
            j0=len(draws)-len(e['extra'])
            for j,src in enumerate(np.repeat(e['elite'],3)):
                draw=draws[j0+j]
                if draw[0]!='normal':raise ValueError('Refinement is no longer one ordinary draw')
                self.ancestry[k+j].update(draw_ordinals=[j0+j],raw=[draw],
                                      effective_parent=bank.signature(e['goals'][int(src)]))
        return self.on_event


class StopPrefix(Exception):
    pass


def replay(spec,side,arena,res,raw,ready,actor):
    doc=load(DATA[spec['group']][side])
    j=spec['index']; r=doc['rows'][j]; c=doc['cards'][j]
    n0,stock=start(spec,side)
    actor.priors.online=deque(stock,maxlen=len(stock))
    actor.serial=n0
    if actor.priors.digest()!=r['memory']['before']:
        raise ValueError('Restored independent point-start bank differs')
    search=actor.search; exchange=arena.exchange; chosen=spec['tick']; now=0
    obs=NoiseLineage(actor,'tt178',n0)
    rng_trace=[];counter={}
    def watch(t,*args):
        p=GeneratorReceipt(actor.rng)
        pre=digest_json(p.real.bit_generator.state)
        tracked=chosen-16<=t<=chosen
        tracer=sys.gettrace()
        actor.rng=p
        try:
            if tracked:sys.settrace(obs.outer)
            return search(t,*args)
        finally:
            sys.settrace(tracer)
            actor.rng=p.real
            rng_trace.append(dict(tick=t,pre=pre,post=digest_json(p.real.bit_generator.state),
                                  calls=dict(Counter(d[0] for d in p.draws))))
            if tracked and obs.trace and obs.trace[-1]['tick']==t:
                obs.trace[-1]['rng']=rng_trace[-1]
    def play(u,f):
        nonlocal now
        if not np.array_equal(np.asarray(u).view(np.uint64),np.asarray(r['actions'][now]).view(np.uint64)):
            raise ValueError(f'Exact archived issued controls drifted at {c["id"]} / {now}')
        y=exchange(u,f)
        if now==chosen:
            result=[e for e in r['events'] if e['time']<=arena.data.time+1.e-8]
            if digest_json(result)!=digest_json(arena.events):
                raise ValueError('Archived physical event prefix drifted')
            counter.update(commands=now+1, rng=rng_trace, windows=obs.trace, requested=u.tolist(),
                           physical_event_sha256=digest_json(result))
            raise StopPrefix
        now+=1
        return y
    mode='live' if spec['group']=='live-write' and side==0 else 'frozen'
    with patch.object(actor,'search',watch),patch.object(actor.priors,'priors',obs.retrieval),patch.object(arena,'exchange',play):
        try:
            mpc.play(arena,*res,ready,c,r['shot'],raw,actor,course.OPTIC,mode,240)
        except StopPrefix:
            pass
    if not counter:raise ValueError('Missing declared causal decision')
    return counter


def audit():
    spec=seal()
    done=_read(OUT) if OUT.exists() else dict(protocol=_hash(PLAN),rows=[],cpu_s=0.)
    if done['protocol']!=_hash(PLAN):raise ValueError('Changed trace protocol')
    cpu,prior=process_time(),done['cpu_s']
    ready=load(OLD)['ready']
    with np.load(mpc.BANK) as f:raw=mpc.DeepField(f,'local')
    with enabled(),mpc.centered(ready):
        a=mpc.arena()
        res=mpc.resources(a)
        lim=res[2:]
        try:
            for case in spec['cases'][len(done['rows']):]:
                arms=[]
                for side in (0,1):
                    if case['group']=='live-write' and side==1:
                        actor=clock.tt.actor_factory(raw,lim,'stock',held=[case['release']])
                    else:
                        season=bank.prior.banks.season
                        coverage=season.fresh.shot.Coverage(_read(season.fresh.RISK))
                        from .tt39_carry_joints import Carried
                        with patch.object(mpc,'Fragments',lambda f,e:Carried(f,e,practice=[course.PRACTICE],held=set())):
                            actor=season.Player(mpc.BANK,raw,coverage=coverage,variant='elastic',budget=28)
                    try:arms.append(replay(case,side,a,res,raw,ready,actor))
                    finally:actor.close()
                done['rows'].append(dict(case=case,arms=arms))
                done.update(cpu_s=prior+process_time()-cpu,complete=len(done['rows'])==len(spec['cases']))
                _write(OUT,done)
                print(case['release'],case['group'], [q['commands'] for q in arms],flush=True)
        finally:
            a.close()


def slots(window):
    res=defaultdict(list)
    if window is None:return res
    for x in window['candidates']:
        if x['kind'] not in ('sample','refinement'):continue
        key=(x['kind'],x.get('effective_parent') or window['candidates'][x['parent']]['sha256'])
        res[key].append(dict(result=x['sha256'],draw=x.get('raw'),ord=x.get('draw_ordinals')))
    return res


def compare(a,b):
    left,right=slots(a),slots(b)
    inter=left.keys()&right.keys()
    stable=[k for k in sorted(inter) if len(left[k])==len(right[k])]
    drift=[k for k in stable if Counter(z['result'] for z in left[k])!=Counter(z['result'] for z in right[k])]
    direct=lambda w:[v['sha256'] for v in w['candidates'] if v['kind'] in ('field','warm','retrieval','pupil')]
    def choice(w):
        k=w['selected']
        if k is None:return None
        e=w['candidates'][k]
        ancestor=w['candidates'][e['parent']]['sha256'] if 'parent' in e else e['sha256']
        p=e.get('effective_parent') or (ancestor if e['kind'] in ('sample','refinement') else None)
        root=e
        while 'parent' in root:
            root=w['candidates'][root['parent']]
        return dict(kind=e['kind'],parent=p,immediate_parent=ancestor,root=root['sha256'],
                    source=w['chosen_source'],chosen=e['sha256'])
    a1,b1=choice(a),choice(b)
    trace_draws='rng' in a and 'rng' in b
    chosen_drift=[bool(v is not None and (v['kind'],v['parent']) in drift) for v in (a1,b1)]
    other_contains_parent=[None if v is None else any(c['sha256']==v['immediate_parent']
                                 for c in w['candidates']) for v,w in ((a1,b),(b1,a))]
    return dict(tick=a['tick'],same_ordered_roots=direct(a)==direct(b),
                same_root_set=set(direct(a))==set(direct(b)),parent_counts_equal=len(left)==len(right)
                  and all(len(left[k])==len(right[k]) for k in inter) and left.keys()==right.keys(),
                shared_sampled_parents=len(inter),stable_multiplicity=len(stable),
                changed_arity_shared=len(inter)-len(stable),not_shared_parents=[len(left)-len(inter),len(right)-len(inter)],
                same_count_changed_children=len(drift),
                changed_packets_at_equal_count=None if not trace_draws else
                    sum(Counter(digest_json(z['draw']) for z in left[k])!=
                        Counter(digest_json(z['draw']) for z in right[k]) for k in drift),
                offset_changes_at_equal_count=None if not trace_draws else
                    sum([z['ord'] for z in left[k]]!=[z['ord'] for z in right[k]] for k in drift),
                same_pre_rng=None if 'rng' not in a or 'rng' not in b else a['rng']['pre']==b['rng']['pre'],
                rng_calls=[(w.get('rng') or {}).get('calls') for w in (a,b)],
                drifted_parents=[dict(kind=k[0],parent=k[1],left=left[k],right=right[k]) for k in drift],
                chosen=[a1,b1],chosen_from_shared_noise_changed_parent=chosen_drift,
                chosen_immediate_parent_available_in_other_pool=other_contains_parent,
                same_selected_sampling_parent=bool(a1 is not None and b1 is not None and
                         a1['parent'] is not None and a1['parent']==b1['parent'] and a1['chosen']!=b1['chosen']))


def previous_selection(windows,tick):
    """Recover deferred ancestry of a final warm-root choice when trace covers it."""
    result=[]
    while tick in windows:
        w=windows[tick]
        i=w['selected']
        if i is None:
            result.append(dict(tick=tick,unresolved='no recorded selected plan'))
            break
        picked=w['candidates'][i]
        root=picked
        while 'parent' in root:
            root=w['candidates'][root['parent']]
        result.append(dict(tick=tick,kind=picked['kind'],parent=picked.get('effective_parent'),
                           picked=picked['sha256'],root=root['sha256'],root_kind=root['kind']))
        if root['kind']!='warm': break
        prev=root['previous_choice_tick']
        if prev>=tick:
            raise ValueError('Warm ancestry did not go to an earlier decision')
        if prev not in windows:
            result.append(dict(tick=prev,unresolved='earlier than ancestry capture'))
        tick=prev
    return result


def summarize():
    receipt=_read(OUT);p=_read(PLAN)
    if receipt['protocol']!=_hash(PLAN) or not receipt['complete']:
        raise ValueError('Incomplete independent replay audit')
    legacy=_read(lineage.SOURCE)['rows']
    old=next(r for r in legacy if r['mode']=='before')
    original=[dict(mode=r['mode'],windows=[compare(a,b) for a,b in zip(old['windows'],r['windows'],strict=True)])
              for r in legacy if r['mode']!='before']
    rows=[]
    for r in receipt['rows']:
        left,right=r['arms']
        A={a['tick']:a for a in left['windows']}
        B={b['tick']:b for b in right['windows']}
        results=[compare(A[t],B[t]) for t in sorted(A.keys()&B.keys())]
        all_rng_a={a['tick']:a for a in left['rng']}
        all_rng_b={b['tick']:b for b in right['rng']}
        first_rng=next((t for t in sorted(all_rng_a.keys()&all_rng_b.keys())
                     if all_rng_a[t]['pre']!=all_rng_b[t]['pre']),None)
        first_count=next((t for t in sorted(all_rng_a.keys()&all_rng_b.keys())
                     if all_rng_a[t]['calls']!=all_rng_b[t]['calls']),None)
        paid=r['case']['exact_offer_paid']
        targeted=next((a for a in results if a['tick']==r['case']['tick']),None)
        rows.append(dict(case=r['case'],first_unequal_rng_state=first_rng,first_unequal_random_count=first_count,
                         warm_ancestry=[previous_selection(w,r['case']['tick']) for w in (A,B)],
                         same_selected_parent_at_treatment=bool(targeted and targeted['same_selected_sampling_parent']),
                         exact_score_flip=paid[0]!=paid[1],windows=results))
    picked=[r for r in rows if r['same_selected_parent_at_treatment']]
    advance=len(picked)>=2 or any(r['exact_score_flip'] for r in picked)
    _write(SUMMARY,dict(schema='tt178-noise-ancestry-summary',input=_hash(OUT),legacy=original,rows=rows,
                        same_parent_chosen_changes=len(picked),same_parent_score_flips=sum(r['exact_score_flip'] for r in picked),
                        advance_to_sampler=advance))
    print('same selected exact parent',len(picked),'score flips',sum(r['exact_score_flip'] for r in picked),
          'open counterfactual',advance,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('seal','trace','report'))
    {'seal':seal,'trace':audit,'report':summarize}[p.parse_args().stage]()
