"""Separate appending a paid point from evicting an equal chronological prefix."""

import argparse
from collections import deque
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import tt152_single_game_transfer as prior
from .tt4_transfer_trial import _hash, _read, _write
from .tt39_rally_witness import witness
from .tt49_cumulative_memory import identical, load_rows
from .tt80_course_report import matched_subset
from .tt111_course_report import validate

ROOT = Path('artifacts/tt153_memory_factorial')
PLAN = ROOT / 'protocol.json'
PRE, POST = prior.comparison.TRAINED, prior.POST
ARCHIVED = {'before': (prior.CONTROLS['known'],1), 'after': (prior.timing.OUT,1)}
VARIANTS = ('add-only','evict-only')
course, mpc = prior.banks.course, prior.banks.course.mpc


def weights(p):
    return p.with_suffix('').with_suffix('.npz')


def signature(array):
    return sha256(np.ascontiguousarray(array,dtype='<f8').tobytes()).hexdigest()


def split():
    before, after=load_rows(PRE),load_rows(POST)
    d=_read(POST); n=d['earned_fragments']
    if len(before)!=768 or len(after)!=768 or n!=29 or d['earned_returns']!=7:
        raise ValueError('Expected exactly one known paid 29-fragment update')
    if not all(identical(a,b) for a,b in zip(before[n:],after[:-n],strict=True)):
        raise ValueError('Cannot isolate chronological 739-fragment intersection')
    with np.load(weights(PRE)) as parent, np.load(weights(POST)) as child:
        s0,s1=[int(x['serial']) for x in (parent,child)]
    if s1!=s0+1 or not all(t[0]=='live' and t[1]==s1 for _,_,t in after[-n:]):
        raise ValueError('The tail is not entirely acquired during the preceding seven-return game')
    return before, before[:n], before[n:], after[-n:], s0,s1


def bank_state(data,s):
    memory=mpc.Fragments.__new__(mpc.Fragments)
    memory.online=deque(data,maxlen=len(data))
    return SimpleNamespace(priors=memory,serial=s)


def exemplar():
    games={k:(_read(f),j) for k,(f,j) in ARCHIVED.items()}
    a,i=games['before']; b,j=games['after']
    if a['cards'][i]!=b['cards'][j] or a['ready']!=b['ready'] or a['rows'][i]['shot']!=b['rows'][j]['shot']:
        raise ValueError('Mismatch in historical record control body, release, or drawn opponent')
    card=a['cards'][i]
    if card['id']!=9884 or a['rows'][i]['score']['learner']!=17 or b['rows'][j]['score']['learner']!=72:
        raise ValueError('Not the chosen record and its original frozen baseline')
    return card,games


def seal(feeds):
    old,evicted,shared,paid,s0,s1=split()
    card,source=exemplar()
    d=_read(POST); coach=d['cards'][0]
    if coach['id']!=3786:
        raise ValueError('Wrong causal training point')
    ROOT.mkdir(exist_ok=True,parents=True)
    variants={}
    for name,rows in zip(VARIANTS,(old+paid,shared),strict=True):
        bank=bank_state(rows,s1)
        f=ROOT/f'{name}-bank.json'
        checksum=course.save(bank,weights(f))
        manifest=dict(cards=[coach],rows=[dict(memory=dict(after=bank.priors.digest()))],checkpoint_sha256=checksum,
                      serial=s1,slots=len(rows),legacy_offset=len(evicted) if name=='evict-only' else 0,
                      earned_slots=len(paid) if name=='add-only' else 0)
        if f.exists() and _read(f)!=manifest:
            raise ValueError('Changing proposed memory treatment')
        _write(f,manifest)
        variants[name]=dict(manifest=_hash(f),weights=checksum,slots=len(rows))
    files=(PRE,POST,weights(PRE),weights(POST),prior.PLAN,*[x[0] for x in ARCHIVED.values()],
           prior.timing.ROOT/'record-controls.json',prior.timing.ROOT/'boundary-frozen-game-002-72.json',feeds,
           mpc.BANK,course.PRACTICE,course.OPTIC,prior.banks.season.fresh.RISK)
    result=dict(schema='tt153-one-paid-game-memory-factorial-1',practice=[card],input_sha256={str(p):_hash(p) for p in files},
         preceding=coach, before_serial=s0, comparison_serial=s1, evicted=len(evicted), shared=len(shared), added=len(paid),
         tags=dict(evicted=[repr(r[2]) for r in evicted],added=[repr(r[2]) for r in paid]), variants=variants,
         rule='The selected post-hoc 9884 record gained 17 to 72 when the original arm observed a different, seven-return point on 3786. The pre and post archives are exact chronological 768-slot banks. Add-only keeps every old row and appends all 29 paid rows, preserving chronological order. Evict-only drops only the displaced 29 oldest rows. Each counterfactual starts from its declared unchanged bank and plays exactly one whole native point with frozen updates, identical fixture, measured launch, observer and continuous reactive TT37 goal seeds. Other held exams are left untouched. This is a causal comparison on one already selected point, not generalized efficacy.')
    if PLAN.exists() and _read(PLAN)!=result:
        raise ValueError('Memory counterfactual contract changed')
    _write(PLAN,result)
    print('sealed',card['id'],'old/shared/paid',len(old),len(shared),len(paid),'serial',s0,s1,flush=True)


def checked():
    p=_read(PLAN)
    if any(_hash(Path(k))!=v for k,v in p['input_sha256'].items()):
        raise ValueError('Changed original memory or record')
    for m,d in p['variants'].items():
        path=ROOT/f'{m}-bank.json'
        if _hash(path)!=d['manifest'] or _hash(weights(path))!=d['weights']:
            raise ValueError('Changed counterfactual motor bank')
    return p


def play(stage,feeds):
    p=checked(); src=ROOT/f'{stage}-bank.json'
    n=p['variants'][stage]['slots']; dest=ROOT/(stage+'.json.gz')
    if dest.exists():
        raise ValueError('One full native replica for each prescribed condition was already executed')
    args=SimpleNamespace(mode='frozen',deck='practice',n=1,feeds=feeds,cap=240,resume=False)
    load=course.resume; original=mpc.play

    def resized(actor,file,doc):
        if file==weights(src):
            actor.priors.online=deque(maxlen=n)
        return load(actor,file,doc)

    def record(*args,**kw):
        actor=args[10]; proposal=actor.priors.priors
        table={}
        for j,(x,g,tag) in enumerate(actor.priors.online):
            tagcategory='added-credit' if isinstance(tag,tuple) and tag[:2]==('live',p['comparison_serial']) else 'old-credit'
            table.setdefault(signature(g),[]).append(dict(slot=j,tag=repr(tag),category=tagcategory))
        retrieval=[]

        def trace(x,q,ref,limit):
            selected=proposal(x,q,ref,limit)
            retrieval.append(dict(tick=actor.engine.tick,query=mpc.query(x,q,ref).tolist(),
                 candidates=[dict(sha256=signature(g), online=online, matches=table.get(signature(g),[]) if online else []) for g,online in selected]))
            return selected

        with patch.object(actor.priors,'priors',trace):
            r=original(*args,**kw)
        r['retrieval']=retrieval
        return r

    with patch.object(course,'resume',resized),patch.object(mpc,'play',record):
        prior.banks.evaluate(args,src,PLAN,dest)
    d=_read(dest); row=d['rows'][0]; validate(d['cards'][0],row)
    if d['cards']!=p['practice'] or row['memory']['before']!=_read(src)['rows'][-1]['memory']['after'] or row['memory']['before']!=row['memory']['after']:
        raise ValueError('Frozen capacity/digest not preserved throughout the actual point')


def first_change(a,b):
    return next((i for i,(x,y) in enumerate(zip(a['actions'],b['actions'])) if x!=y),None)


def decision_at(r,t):
    return next((s for s in reversed(r['searches']) if s['tick']<=t),None)


def paid_rows():
    p=checked(); card=p['practice'][0]; _,original=exemplar()
    rows={k:d['rows'][j] for k,(d,j) in original.items()}
    for key in VARIANTS:
        d=_read(ROOT/(key+'.json.gz'))
        if d['cards']!=[card]:
            raise ValueError('Different actual control game')
        rows[key]=d['rows'][0]
    return p,card,rows


def align_raw_proposal(name,row,t):
    if t is None or name not in VARIANTS:
        return None
    window=decision_at(row,t)
    if not window or window['tick']!=t or window['chosen']!='credited':
        return None
    r=next(x for x in row['retrieval'] if x['tick']==t)
    bank=load_rows(ROOT/f'{name}-bank.json')
    a=mpc.arena(width=64,height=48)
    try:
        axes=a._arm_ids[1][2]
        stride=a._joint_increments[axes]*(a.control_dt/a.model.opt.timestep)
        lo,hi=a._joint_low[axes],a._joint_high[axes]
    finally:
        a.close()
    ref=np.asarray(_read(mpc.BANK.with_suffix('.json'))['ready'])
    for u in row['actions'][:t]:
        ref=np.clip(ref+np.asarray(u)*stride,lo,hi)
    stop=min(t+mpc.LEASE,next((x['tick'] for x in row['searches'] if x['tick']>t),len(row['actions'])))
    errors=[]
    for note in r['candidates']:
        for m in note['matches']:
            goals=bank[m['slot']][1]
            if signature(goals)!=note['sha256']:
                raise ValueError('Selected recorded joint path differs from its own bank entry')
            prev=ref.copy(); tape=[]
            for g in goals[:stop-t]:
                u=np.clip((np.clip(g,lo,hi)-prev)/stride,-.8,.8)
                prev=np.clip(prev+u*stride,lo,hi)
                tape.append(u)
            errors.append(dict(m,sha256=note['sha256'],maximum_signed_abs_difference=float(np.max(np.abs(np.asarray(tape)-row['actions'][t:stop])))))
    return dict(tick=t,compiled_ticks=stop-t,matches=[x for x in errors if x['maximum_signed_abs_difference']<=1e-10],all=errors)


def report():
    p,c,rows=paid_rows()
    details={}
    for key,row in rows.items():
        s=validate(c,row)
        compare={}
        for k,start in rows.items():
            if key==k:
                continue
            t=first_change(start,row)
            shared=matched_subset([start],[row])
            if t is not None:
                prefix=[e for e in start['events'] if e['step']<=t]
                if prefix!=[e for e in row['events'] if e['step']<=t]:
                    raise ValueError('Different physical prefix before the first changed action')
            compare[k]=dict(first_changed=t,shared_arrivals=shared, identical_tape=row['actions']==start['actions'],
                            old_decision=None if t is None else decision_at(start,t), new_decision=None if t is None else decision_at(row,t),
                            true_scores_when_same_native_prefix= None if t is None else mpc.audit(prefix,opening_side=1)['learner'])
        details[key]=dict(own=s['learner'],opponent=s['opponent'],paid_ticks=len(row['actions']),total_cpu_s=row['runtime_cpu_s'],
                          comparisons=compare, memory=row['memory'],
                          first_raw_credit=align_raw_proposal(key,row,compare.get('before',{}).get('first_changed')),
                          first_raw_credit_to_post=align_raw_proposal(key,row,compare.get('after',{}).get('first_changed')))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=details,postselected=True))
    print({k:(d['own'],d['opponent'],d['comparisons'].get('before',{}).get('first_changed')) for k,d in details.items()},flush=True)


def verify_native():
    _,card,rows=paid_rows()
    for key in VARIANTS:
        r=rows[key]
        name=next((k for k in ARCHIVED if r['actions']==rows[k]['actions'] and r['events']==rows[k]['events']),None)
        out=ROOT/(key+'-replay.json')
        if name:
            proof=prior.timing.ROOT/('comparison-initial.json' if name=='before' else 'boundary-frozen-game-002-72.json')
            _write(out,dict(reused_unmodified_cad=_hash(proof),reused_name=name,exact_actions=True,exact_events=True,
                            controls=len(r['actions']),own=r['score']['learner'],opponent=r['score']['opponent'],clearance=_read(proof)['clearance']))
        else:
            witness(ROOT/(key+'.json.gz'),card['id'],out,False,0)
            saved=_read(out)
            if saved['own']!=r['score']['learner'] or saved['opponent']!=r['score']['opponent'] or saved['launches']!=1 or saved['clearance']['penetration_samples']:
                raise ValueError('Actual complete counterfactual did not reproduce cleanly')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('seal',*VARIANTS,'report','verify'))
    p.add_argument('--feeds',type=Path,default=Path('/tmp/tt25-rallies.json'))
    a=p.parse_args()
    if a.mode=='seal': seal(a.feeds)
    elif a.mode=='report': report()
    elif a.mode=='verify': verify_native()
    else: play(a.mode,a.feeds)
