"""Prospective frozen-arm replay of off-policy coreset and age-matched banks."""
import argparse
from collections import Counter, deque
from pathlib import Path
from time import process_time
import sys
from unittest.mock import patch

import numpy as np

from . import tt239_streaming_coreset as build
from . import tt153_memory_trace as lineage
from .tt19_view_full_game import digest_json
from .tt37_opponent import draw
from .tt37_opponent_audit import guarded
from .tt39_carry_joints import Carried
from .tt41_shallow_grip import GripClearance
from .tt4_transfer_trial import _hash, _read, _write
from .tt49_cumulative_memory import load_rows
from .tt54_training_speedups import enabled
from .tt111_course_report import validate

ROOT,MP,COURSE=build.ROOT,build.MP,build.COURSE
PLAN=build.PLAN
TRIAL=ROOT/'assessment.json.gz'
TRACE=ROOT/'source-decisions.json.gz'


class Stop(Exception):
    pass


class Origin(lineage.Lineage):
    def __init__(self,actor,rid,ages,early_retained):
        super().__init__(actor,'tt239',-10)
        self.labels={}
        for j,((state,goal,tag),age) in enumerate(zip(actor.priors.online,ages,strict=True)):
            key=lineage.study.signature(goal)
            self.labels.setdefault(key,[]).append(dict(state=state,slot=j,tag=repr(tag),age=int(age),
                             exact_bank_member=build.signature((state,goal,tag)),
                             age32_retained_in_final_FIFO=bool(build.signature((state,goal,tag)) in early_retained)))
        self.by_tick={}
        self.plans=[]

    def on_event(self,frame,event,arg):
        out=super().on_event(frame,event,arg)
        if event=='return':
            env=frame.f_locals; n=self.trace[-1]; t=n['tick']
            if not self.actor.notes or self.actor.notes[-1]['tick']!=t:
                return out
            raw=self.actor.notes[-1]
            user=n['selected'] if n['selected'] is not None else int(env['chosen']) if raw.get('prepare') else None
            if user is None:
                n['compact']=dict(tick=t,actual=False,considered_roots=n['lookup'])
                return out
            path=lineage.lineage(user,n)
            root=path[-1]
            upstream=[]
            if root['kind']=='warm':
                prev=self.by_tick.get(root['previous_choice_tick'])
                upstream=prev['direct_roots'] if prev else []
            n['compact']=dict(tick=t,actual=True,issued_kind=raw.get('chosen') or raw.get('prepare'),
                declared_legal=raw.get('chosen') is not None,direct_roots=root.get('prior',{}).get('matches',upstream),
                chosen_path=path,considered_roots=n['lookup'])
        return out


def seal():
    q=_read(ROOT/'built.json'); left=_read(build.OLD);right=_read(build.FINAL)
    if q['stream']!=_hash(build.STREAM) or list(q['stats']['age_match']['learned_by_age'])!=list(q['stats']['coreset']['learned_by_age']):
        raise ValueError('Need one exact stream and age balance')
    fs=(build.START,build.SHORT.weights(build.START),build.END,build.SHORT.weights(build.END),
        build.OLD,build.FINAL,build.STREAM,ROOT/'built.json',ROOT/'coreset.npz',ROOT/'age_match.npz',
        MP.BANK,COURSE.PRACTICE,COURSE.OPTIC,build.SHORT.season.fresh.RISK,
        Path(__file__).resolve().relative_to(Path.cwd()),Path(build.__file__).resolve().relative_to(Path.cwd()))
    changes=q['held_factual']
    discrepancies=sorted(changes,key=lambda x:x['returns'][1]-x['returns'][0])
    # Explicitly selected descriptive audit only. Both novel bank assessments
    # use ordinary fixed assignment order (not these historical outcomes).
    origins=[discrepancies[0],discrepancies[1],discrepancies[-1]]
    p=dict(schema='tt239-equal-allocation-off-policy-frozen-1',
           sources={str(f):_hash(f) for f in fs},assess=left['cards'],ready=left['ready'],
           old_bank_start=left['rows'][0]['memory']['before'],old_bank_end=right['rows'][0]['memory']['before'],
           original_assigned_diagnostic=origins, blocks=[list(range(8)),list(range(8,16))],
           rule='The equal-capacity coreset and matched-age random control see the identical actual FIFO practice '
                'credit stream offline. Evaluate first eight unfiltered original held ordinary full games in original '
                'assigned order with frozen banks. Compare to both original archived matched exact games. '
                'No redraw, radius/timing tuning, reload or further native search budget. Candidate lineage is '
                'read-only. Postselected archival prefixes are solely descriptive and carry no test result weight. '
                'They are the two largest original losses and largest original gain.',
           next8='First block needs >=8 returns over FIFO, >=4 over the same-age random control, more wins than '
                 'losses versus both, >=3 distinct point improvements over FIFO, and scored uses of at least one '
                 'genuinely later learned root (not exact older duplicate) on each of two release IDs. '
                 'Then finish all remaining identical exam assignments, no edit or tuning. Do not alter the '
                 'separate independently held TT240 roster.',
           deployment='Do not call archived credit alternative-policy-acquired. Only consider an online version '
                      'after a repeatable paid effect with both skill retention and newly acquired motor use.')
    if PLAN.exists() and _read(PLAN)!=p:raise ValueError('Do not edit a sealed assessment')
    if not PLAN.exists():_write(PLAN,p)


def verified():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['sources'].items()):
        raise ValueError('Source or implementation seal differs')
    return p


def settings(plan):
    before,after=_read(build.OLD),_read(build.FINAL)
    orig,new=load_rows(build.START),load_rows(build.END)
    stream,when,_=build.read_motion(build.STREAM)
    timeline={build.signature(v):int(t) for v,t in zip(stream,when,strict=True)}
    banks=dict(old=(orig,np.zeros(build.NUM,dtype=int),build.clock(build.START)),
               fifo=(new,np.asarray([timeline[build.signature(v)] for v in new]),build.clock(build.END)),
               **{k:build.read_motion(ROOT/f'{k}.npz') for k in ('coreset','age_match')})
    possible={build.signature(v) for v in new}
    old_commands={lineage.study.signature(v[1]) for v in orig}
    if plan['assess']!=before['cards'] or plan['assess']!=after['cards']:
        raise ValueError('Held native laws differ between snapshots')
    return before,after,banks,possible,old_commands


def issue(a,res,ready,card,shot,raw,guard,bank,ends,exclude,old_goals,control=None,stop=None):
    rows,ages,serial=bank
    with patch.object(MP,'Fragments',lambda b,e:Carried(b,e,practice=[COURSE.PRACTICE],held=exclude)):
        actor=build.SHORT.ContinuePlayer(MP.BANK,raw,variant='elastic',budget=28,
                     coverage=build.SHORT.season.fresh.shot.Coverage(_read(build.SHORT.season.fresh.RISK)))
    actor.priors.online=deque(rows,maxlen=build.NUM)
    actor.serial=serial
    digest=actor.priors.digest()
    trace=Origin(actor,card['id'],ages,ends)
    search, step, exchange=actor.search, actor.step, a.exchange
    i=0; archive={}; sent=[]; start_launch=a.launches

    def call(t,*args):
        if stop is not None and t<stop-18:
            return search(t,*args)
        tracer=sys.gettrace()
        try:
            sys.settrace(trace.outer)
            return search(t,*args)
        finally:
            sys.settrace(tracer)
            v=trace.trace.pop()
            q=v['compact']
            if q['actual']:
                trace.by_tick[t]=q
            if q['actual'] or stop is not None:
                trace.plans.append(q)

    def control_step(t,eye,x,q,ref,base):
        ans=step(t,eye,x,q,ref,base)
        if t in trace.by_tick:
            v=trace.by_tick[t]
            v['public_query']=None if x is None else MP.query(x,q,ref).tolist()
            v['issued_nonzero']=False
        return ans

    def control_send(u,f):
        nonlocal i
        if guard is not None and i==0:
            guarded(a,guard)
        got=np.asarray(u)
        if control is not None and not np.array_equal(got.view(np.uint64),np.asarray(control['actions'][i]).view(np.uint64)):
            raise ValueError(f'Original ordinary command does not reproduce {card["id"]} at {i}')
        if i in trace.by_tick:
            v=trace.by_tick[i];v['issued_nonzero']=bool(np.max(abs(got[:5]))>1e-9)
            v['signed_issued_control']=got.tolist()
        sent.append(got.tolist())
        reply=exchange(u,f);i+=1
        if guard is not None and a.clearance_result()['penetration_samples']:
            raise ValueError('Native CAD penetration')
        if stop is not None and i==stop+1:
            expected=[e for e in control['events'] if e['step']<=i]
            if digest_json(a.events)!=digest_json(expected):
                raise ValueError('Factual native source prefix changed')
            archive.update(skipped_full_game=True,actions=i,events=digest_json(a.events),plans=trace.plans,
                           bank=digest)
            raise Stop()
        return reply

    try:
        with (patch.object(actor,'search',call),patch.object(actor,'step',control_step),
              patch.object(actor.priors,'priors',trace.retrieval),patch.object(a,'exchange',control_send)):
            try:
                row=MP.play(a,*res,ready,card,shot,raw,actor,COURSE.OPTIC,'frozen',240)
            except Stop:
                return archive
        if row['memory']['before']!=digest or row['memory']['after']!=digest or a.launches!=start_launch+1:
            raise ValueError('Frozen race chamber reset, repeat, or learned unexpectedly')
        term=row['events'][-1]
        if row['score']['returns']<240 and term['kind'] not in ('point','let','timeout'):
            raise ValueError('Native full held point did not finish')
        score=validate(card,row)
        for leg,request in enumerate(row['placements']['requested']):
            expected,_=draw(card,leg,'random',None)
            if request['draw']!='random' or request['target']!=list(expected):
                raise ValueError('The independent regulation opponent draw changed')
        offers=row['placements']['delivered']
        learned=[]
        for j,o in enumerate(offers):
            if not o['near_landed'] or not o['near_contact']:
                continue
            at=o['near_contact']['time']
            options=[]
            for v in trace.plans:
                if not v['actual'] or not v['declared_legal'] or not v['issued_nonzero']:
                    continue
                if o['far_contact']['time']<=v['tick']*MP.DT<=at and v['direct_roots']:
                    eligible=any(any(p['sha256'] not in old_goals for p in v['chosen_path']
                                     if 'prior' in p) for root in v['direct_roots'] if root['age']>0)
                    if eligible:
                        options.append(v)
            if options:
                learned.append(dict(first_paid_leg=j,near=o['near_contact'],answered=j+1<len(offers),
                                    selected=[v['tick'] for v in options]))
        cad=a.clearance_result()
        if guard is not None and cad['samples']!=round(a.data.time/a.model.opt.timestep):
            raise ValueError('Not a fully CAD-audited held point')
        return dict(row=row,score=score,plans=trace.plans,new_used_on_paid=learned,cad=cad)
    finally:
        actor.close()


def replay(mode):
    p=verified(); before,after,banks,ends,old_goals=settings(p)
    outpath=TRACE if mode=='trace' else TRIAL
    out=_read(outpath) if outpath.exists() else dict(protocol=_hash(PLAN),rows=[],cpu_s=0.,complete=False)
    if out['protocol']!=_hash(PLAN) or out['complete']:
        raise ValueError('Completed or changed archive')
    if mode=='trace':
        todo=[v['i'] for v in p['original_assigned_diagnostic']]
        roles=('old','fifo')
    else:
        todo=p['blocks'][0]+p['blocks'][1]
        roles=('coreset','age_match')
    with np.load(MP.BANK) as z:raw=MP.DeepField(z,'local')
    exclude={v['id'] for v in p['assess']}
    cpu0=out['cpu_s']; now=process_time()
    with enabled(),MP.centered(p['ready']):
        a=MP.arena(); res=MP.resources(a); shadow=MP.arena(width=64,height=48,detail='cad')
        guard=GripClearance(shadow.model,stock=True)
        try:
            for j,i in enumerate(todo):
                if j<len(out['rows']):continue
                if mode!='trace' and j==8:
                    out['first_block']=assessment(out['rows'])
                    _write(outpath,out)
                    if not out['first_block']['advance']:
                        break
                c=p['assess'][i]; x,y=before['rows'][i],after['rows'][i]
                if x['shot']!=y['shot']:raise ValueError('Original exams do not share same physical launch')
                s=dict(index=i,id=c['id'],control_own=[x['score']['learner'],y['score']['learner']],arms={})
                for role in (roles if j%2==0 else tuple(reversed(roles))):
                    base,stop=None,None
                    if mode=='trace':
                        base=x if role=='old' else y
                        stop=next(h for h,(u,v) in enumerate(zip(x['actions'],y['actions'])) if u!=v)
                    s['arms'][role]=issue(a,res,p['ready'],c,x['shot'],raw,guard if mode!='trace' else None,
                                          banks[role],ends,exclude,old_goals,base,stop)
                    print('TT239',mode,c['id'],role,
                          s['arms'][role].get('score',{}).get('learner'),flush=True)
                out['rows'].append(s)
                out['cpu_s']=cpu0+process_time()-now
                _write(outpath,out)
        finally:
            res[0].close();a.close();shadow.close()
    if mode!='trace':
        out['assessment']=assessment(out['rows'])
    out['complete']=True
    _write(outpath,out)


def matched_events(a,b):
    def table(row):
        return {digest_json([o['far_contact'],o['near_bounce']]):bool(o['near_landed'])
                for o in row}
    c,d=table(a),table(b); common=c.keys()&d.keys()
    return dict(matching_arrivals=len(common),net=sum(int(d[k])-int(c[k]) for k in common),
                gained=sum(not c[k] and d[k] for k in common),lost=sum(c[k] and not d[k] for k in common))


def assessment(rows):
    counts=[(*r['control_own'],*(r['arms'][k]['score']['learner'] for k in ('age_match','coreset'))) for r in rows]
    a=np.asarray(counts); cnew=a[:,3]
    diffs=dict(fifo=cnew-a[:,1],age_match=cnew-a[:,2],old=cnew-a[:,0])
    new_paid=[r['id'] for r in rows if any(v['answered'] for v in r['arms']['coreset']['new_used_on_paid'])]
    detail=_read(build.OLD),_read(build.FINAL)
    exact={}
    for k in ('old','fifo','age_match'):
        entries=[]
        for r in rows:
            j=r['index']; s=r['arms']['coreset']['row']
            orig=(detail[k=='fifo']['rows'][j] if k in ('old','fifo') else r['arms'][k]['row'])
            entries.append(matched_events(orig['placements']['delivered'],s['placements']['delivered']))
        exact[k]=dict(sum((Counter(v) for v in entries),Counter()))
    wins={k:int(sum(v>0)) for k,v in diffs.items()}
    losses={k:int(sum(v<0)) for k,v in diffs.items()}
    sums={k:int(sum(v)) for k,v in diffs.items()}
    gate=(sums['fifo']>=8 and sums['age_match']>=4 and wins['fifo']>=3
          and all(wins[k]>losses[k] for k in ('fifo','age_match')) and len(set(new_paid))>=2)
    return dict(returns=dict(zip(('old','fifo','age_match','coreset'),map(int,a.sum(axis=0)),strict=True)),
                paired_deltas={k:v.tolist() for k,v in diffs.items()},sum_deltas=sums,
                each_case=counts,wins=wins,losses=losses,
                new_actual_answered_ancestor_releases=new_paid,matched=exact,advance=bool(gate))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['seal','trace','exam'])
    s=ap.parse_args().stage
    seal() if s=='seal' else replay(s)
