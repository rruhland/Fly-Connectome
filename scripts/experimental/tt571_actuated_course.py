"""Collect only preferences earned by exactly deployable TT571 student feedback."""
import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import (tt546_install as roi, tt553_relative_practice as receipts, tt556_relative_replication as old,
               tt562_rehearsal_course as roster, tt568_full_streaks as full, tt568_fixed_lineage as skill)
from .tt44_paired_credit import State
from .tt533_coupled_course import freeze_helpers, restore_helpers
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT=Path('artifacts/tt571_actuated_course')
PLAN=ROOT/'protocol.json'
S=skill.S
WIDTHS=('compact','lateral')
MODES=('zero','paired','absolute')
SEED=5711903
DRAW=S.C.plan.DRAW
RESPONSE_CAP=300


def grade_record(path,j=0):
    q=_read(Path(path))
    if not q['complete']:return None
    return q['points'][j]


def roots(path,kind,points=(0,)):
    ans=[]
    for j in points:
        q=grade_record(path,j)
        if q is None:continue
        for k,d in enumerate(q['placements']['delivered'][:9]):
            if not d['near_bounce'] or not d['far_contact']:continue
            z=receipts.pair_result(q,k)
            if z is None:continue
            t=d['near_contact'] or q['terminal'];cls='paid' if z['legal'] else 'net' if q['terminal']['reason']=='own_half' and d['near_contact'] else 'other-fault'
            ans.append(dict(id=q['card']['id'],origin=str(path),origin_role=kind,point=j,leg=k,
                width=q['card']['exposure'],early=d['far_contact']['step'],late=t['step'],arrival=z['incoming'],
                archived=cls,archived_next=z['next_legal'],archived_powered=z['powered']))
    return ans


def assign():
    previous=full.check();sources=roster.check()
    protected={r['id']for a in (skill.check()['fit'],skill.check()['held'])for r in a}
    std=[]
    for w in WIDTHS:
        ready=[q for k in ('validation','repeat','search') for q in sources['old'][k]
               if q['width']==w and q['n']>=2 and q['id'] not in protected]
        sentinel=max(ready,key=lambda q:q['n'])
        count=sorted((z for z in ready if z!=sentinel),key=lambda z:digest_json([SEED,'retention',z['id']]))[:5]
        if len(count)!=5:raise ValueError('Need six original complete older streaks per width')
        std.append([sentinel,*count])
    retain=[q for v in zip(*std,strict=True)for q in v]
    held_ids={r['id']for r in retain}
    used=held_ids.copy();C=[]
    # This is the chronological source cohort: choose the source policy and
    # one actual available receive without selecting a future outcome.
    for i,c in enumerate(previous['deck']['assessment']):
        chosen=None
        for j in range(3):
            role=full.ROLES[(i+j)%3];f=full.path('fresh',i,role);q=_read(f)
            if not q['complete']:continue
            opportunity=[a for a in roots(f,role,range(len(q['points']))) if a['id'] not in used]
            if opportunity:
                chosen=min(opportunity,key=lambda z:digest_json([SEED,'ordinary',c['id'],z['id'],z['leg']]))
                break
        if chosen is None:raise ValueError('An original assigned stream supplied no distinct measurable receive')
        used.add(chosen['id']);C.append(dict(chosen,group='chronological'))
    # Disjoint focused roots, equally many harmed/paid and each width.
    corpus=[]
    for i in range(24):
        for source,role in ((old.path('fresh',i,'learned'),'earlier-tt553'),(old.path('retention',i,'learned'),'earlier-tt553')):
            if source.exists():corpus.extend(roots(source,role))
    for i in range(len(previous['old'])):
        for role in full.active('retention'):
            f=full.path('retention',i,role);corpus.extend(roots(f,role))
    for i in range(24):
        f=Path(f'artifacts/tt565_committed_course/train-{i:02}-tt553.json.gz')
        if f.exists():corpus.extend(roots(f,'earlier-tt553'))
    for w in WIDTHS:
        for mark in ('net','paid'):
            cand=sorted((u for u in corpus if u['width']==w and u['archived']==mark),
                        key=lambda u:digest_json([SEED,'balanced',u['id'],u['origin'],u['leg']]))
            n=0
            for r in cand:
                if r['id'] in used:continue
                if mark=='paid' and not r['archived_next']:continue
                C.append(dict(r,group='balanced'));used.add(r['id']);n+=1
                if n==6:break
            if n!=6:raise ValueError(f'Insufficient disjoint factual {w}/{mark}: {n}')
    for i,r in enumerate(C):r['index']=i;r['futures']=[]
    R=np.random.default_rng(SEED+3)
    # Expensive follow-up comparison is reserved in advance on old paid
    # strokes, where the same current payoff otherwise hides the real tradeoff.
    for g in ('chronological','balanced'):
        for w in WIDTHS:
            a=sorted((q for q in C if q['group']==g and q['width']==w and q['archived']=='paid'),
                     key=lambda q:digest_json([SEED,'future',q['id']]))[:2]
            for q in a:q['futures']=[int(x)for x in R.integers(1,2**30,size=2)]
    return C,retain,sources['origins']


def check():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('Changed plated motor law, court, camera or actual source tape')
    return p


def seal():
    if PLAN.exists():return check()
    cases,retention,origins=assign()
    with (patch.object(roster,'ROOT',ROOT),patch.object(roster,'SEED',SEED),
          patch.object(roster,'NEW',{'fresh':24,'online':24})):
        decks,k=roster.fresh_decks()
    assets=[Path(__file__),Path(skill.__file__),skill.MODEL,full.PLAN,full.RESULT,Path(full.__file__),
         roster.PLAN,roster.ROOT/'parity.json',skill.P.TRAIN,Path(skill.P.__file__),S.V.CAM_CHECKPOINT,
         Path(roi.__file__),Path(roi.ROI.__file__),Path(S.C.NEAR.local.partner.__file__),
         *[Path(r['origin'])for r in cases],*[Path(q['source'])for q in retention]]
    p=dict(schema='tt571-student-class-factual-course',seed=SEED,pins={str(f):_hash(f)for f in assets},
           acquisition=cases,retention=retention,retention_origins=origins,deck=decks,registries=k,
           enrollment='24 actual chronological source releases, one actual receive each picked without reference '
                      'to later payment, then 24 other releases with equal net-fault and genuinely paid/following '
                      'controls in both widths. Source trajectories include actual TT568 student-issued actions. '
                      'No selected release or true continuations enter the reserved 24 fresh or 24 online starts, '
                      'and separately paid old full exact tests are untouched by fit.',
           interventions='At each identical actual received cut, compare the unchanged TT553 rate and two fixed '
                         'exactly deployable TT568 current signed residual matrices, paired and absolute. '
                         'No teacher or hidden contact to choose a law; the declared native bracket is a training-only '
                         'evaluator identifying the original received ball. One direct law is held through its '
                         'public inbound phase; ordinary TT553 handles the real following reply. Use public ROI. '
                         'A worker-local copy after the actual verified physical prefix may restore the entire '
                         'native/renderer-history/partner workspace. Each worker compares a warm suffix to an '
                         'independent exact physical replay before using the cache.',
           futures='Two separate preassigned actual far request seeds after the target on up to eight protected '
                   'received states. Open only on outcomes where at least two laws really paid and were '
                   'physically answered on the original next seed. These never replace the actual current shot '
                   'or its first corresponding camera, q and reference state. Opponent still acts on its own '
                   'current observed body/ball. Distinguish physical offered future legal from unoffered.',
           progress='Require at least four unique improvements over zero, with three genuinely repaired legal '
                    'matched current shots, some in both widths, before opening fresh exams. Same legal current '
                    'and physically offered and answered next award are primary. Unavailable future receipt not '
                    'scored a loss. Do not infer any benefit from nominal action nor from imputed departure.',
           comparison='Two matched-compute same-function-class pupils learn from 24 chronological versus 24 '
                      'balanced real actuator trials. Primary frozen comparison uses the same 24 complete '
                      'previously untouched fresh streams versus exact TT553, and all 12 earlier complete full '
                      'old continuations separately. Keep errors and regressions. Only meaningful fresh improvement '
                      'with protected reached old skill earns 24 true chronological online streams with the same '
                      'initialized carried, reset and frozen physical actors, differing only in point-end persistence.')
    ROOT.mkdir(exist_ok=True);_write(PLAN,p);return p


def public_feature(x,q,ref,u,prev):
    # Fixed calibrated axes and scales, never allotted width or a future trajectory.
    return skill.phi(x,q,ref,u,prev)


def observed_departure(samples):
    out=[v['x'][3:6] for v in samples if v['x'] is not None and v['x'][4]>.65 and -1.65<v['x'][1]<-.70]
    return None if len(out)<2 else np.median(np.asarray(out[:3]),axis=0).tolist()


def phase_player():return receipts.rails.stock.Player('phased')


def snapshot(c):
    previous=grade_record(c['origin'],c['point']);a,z=S.M.WORLD[0];wide,rig,stride,lo,hi=z
    card,shot=previous['card'],previous['shot'];a.launch(shot,card=card);a.partner.reset(seed=card['seed'])
    eye=roi.observer(rig,a.control_dt,False,wide);pupil=skill.P.Player('learned');clock=phase_player()
    ref=np.asarray(_read(S.C.NEAR.source.PLAN)['ready']).copy();prev=a.joints.copy();t0=process_time()
    for t,u_old in enumerate(previous['actions']):
        q=a.joints.copy();_,x,_,_,_=eye.step(t,wide,q)
        u=pupil.command(x,q,ref,stride,lo,hi);clock.command(x,q,ref,stride,lo,hi)
        if c['early']<=t<c['late'] and x is not None and x[4]<-.85 and clock.prior.age==0:
            if receipts.prefix_digest(a.events,t)!=receipts.prefix_digest(previous['events'],t):
                raise ValueError('Original archived event prefix does not reproduce')
            far=next((v['far_contact']for v in previous['placements']['delivered'] if v['leg']==c['leg']),None)
            if far is None:raise ValueError('Already enrolled actual delivery is absent')
            return dict(plant=State(a),helpers=freeze_helpers(),camera=deepcopy(eye.camera.prior),
                        vision=deepcopy(eye.base,{id(rig):rig}),pupil=deepcopy(pupil),color=a.model.geom_rgba.copy(),
                        card=card,shot=shot,cut=dict(t=t,x=x.tolist(),q=q.tolist(),ref=ref.tolist(),u=u.tolist(),prev=prev.tolist(),
                        feature=public_feature(x,q,ref,u,prev).tolist(),prefix=digest_json(previous['actions'][:t])),
                        prefix_s=process_time()-t0)
        applied=np.asarray(u_old);_,_,done,cap,_=a.exchange(applied,S.MP.FAR_COMMAND)
        ref=np.clip(ref+stride*applied,lo,hi);prev=q
        if done or cap:break
    return None


def branch(c,color,seed,m,s):
    if s is None:return dict(mode=color,future_seed=seed,scorable=False,reason='no_reached_public_cue')
    a,z=S.M.WORLD[0];wide,rig,stride,lo,hi=z
    s['plant'].restore(a);restore_helpers(s['helpers']);a.model.geom_rgba[:]=s['color']
    eye=roi.observer(rig,a.control_dt,False,wide);eye.base=deepcopy(s['vision'],{id(rig):rig});eye.camera.prior=deepcopy(s['camera'])
    pupil=deepcopy(s['pupil']);t0=process_time();r=s['cut'];t=r['t']
    x,q,ref,u,prev=[np.asarray(r[k]) for k in ('x','q','ref','u','prev')]
    action=[];seen=[];expired=False;done=capped=False
    score=rally_outcomes(a.events)
    near=sum(v['legal'] for v in score);offered=len(score)
    # The live requested far ball is solved independently for each branch.
    # The only changed draw in the extra-futures assay is its next seed.
    rule=lambda card,leg:DRAW(card if seed is None or leg<=c['leg'] else dict(card,reply_seed=seed),leg)
    with patch.object(S.M.C.core,'draw',rule):
        for j in range(RESPONSE_CAP):
            if j:
                q=a.joints.copy();_,x,_,_,_=eye.step(t+j,wide,q);u=pupil.command(x,q,ref,stride,lo,hi)
            if x is not None and x[4]>.85:expired=True
            send=u if expired or color=='zero' else skill.direct(m[color],x,q,ref,stride,lo,hi,u,prev)
            seen.append(dict(t=t+j,x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist(),
                             change=float(max(abs(send-u)))))
            action.append(send.tolist());prev=q
            _,_,done,capped,info=a.exchange(send,S.MP.FAR_COMMAND)
            ref=np.clip(ref+stride*send,lo,hi)
            for v in info['events']:
                if v['kind']!='legal_return':continue
                if v['side']==-1:offered+=1
                elif offered:near+=1
            if done or capped or near>=c['leg']+2:break
    row=dict(mode=color,future_seed=seed,cut=r,events=list(a.events),placements=a.point_placements(),
        actual_suffix=action,public_suffix=seen,termination=bool(done),cap=bool(capped),
        unresolved=not(done or near>=c['leg']+2),roi=dict(eye.camera.count),cpu_s=process_time()-t0)
    q=receipts.pair_result(row,c['leg'])
    row.update(target=q,scorable=bool(q and q['incoming']==c['arrival'] and not row['unresolved']),departure=observed_departure(seen))
    return S.C.servo.util.normalize(row)


def fpath(c,mode,trial=0):return ROOT/f"acq-{c['index']:02}-{mode}-{trial}.json.gz"


def play(core,part,parts):
    p=check();m=_read(skill.MODEL);plan=_hash(PLAN);S.C.worker([core]);verified=False
    for c in p['acquisition']:
        if c['index']%parts!=part:continue
        if all(fpath(c,a).exists()for a in MODES):
            previous={a:_read(fpath(c,a))for a in MODES}
            follow=sum(v.get('target') is not None and v['scorable'] and v['target']['powered'] for v in previous.values())>=2
            if not follow or all(fpath(c,a,t).exists()for t in range(1,len(c['futures'])+1)for a in MODES):continue
        with patch.object(S.M.C.core,'draw',DRAW),S.C.NEAR.local.partner.enabled([]):
            s=snapshot(c);scores={}
            for a in MODES:
                f=fpath(c,a)
                t=_read(f) if f.exists() else dict(branch(c,a,None,m,s),protocol=plan,case=c['id'])
                if t['protocol']!=plan:raise ValueError('Conflicting settled acquisition case')
                if not f.exists():_write(f,t)
                scores[a]=t
                # Trace equivalence proof on the first no-intervention fork in
                # each worker, before this local reuse is relied upon for many roots.
                if not verified and s and a=='zero':
                    other=branch(c,a,None,m,s)
                    fields=('actual_suffix','events','placements','target','public_suffix')
                    if any(digest_json(t[k])!=digest_json(other[k])for k in fields):raise ValueError('Restored worker-local cut is not exact')
                    _write(ROOT/f'prefix-proof-{part}.json',dict(case=c['id'],protocol=plan,fields=fields,
                                prefix_cpu_s=s['prefix_s'],suffix_controls=len(other['actual_suffix'])))
                    verified=True
                print('TT571 actual',c['index'],c['id'],c['group'],c['leg']+1,a,t['scorable'],
                      None if not t.get('target')else(t['target']['legal'],t['target']['powered'],t['target']['next_legal']),flush=True)
            if sum(t.get('target') is not None and t['scorable'] and t['target']['powered'] for t in scores.values())<2:continue
            for j,seed in enumerate(c['futures'],1):
                for a in MODES:
                    f=fpath(c,a,j)
                    if not f.exists():_write(f,dict(branch(c,a,seed,m,s),protocol=plan,case=c['id']))
                    b=_read(f)
                    if b.get('target') and scores[a].get('target') and b['target']['legal']!=scores[a]['target']['legal']:
                        raise ValueError('Later lottery changed the current payout')
                    print('TT571 future',c['index'],c['id'],a,j,None if not b.get('target')else b['target']['next_legal'],flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('task',choices=('seal','play'))
    a.add_argument('--core',type=int,default=3);a.add_argument('--part',type=int,default=0);a.add_argument('--parts',type=int,default=3)
    q=a.parse_args()
    if q.task=='seal':p=seal();print(_hash(PLAN),dict(Counter((r['group'],r['width'],r['archived'])for r in p['acquisition'])),flush=True)
    else:play(q.core,q.part,q.parts)
