"""Independent whole-game examination of the exact TT568 teacher-free readouts."""
import argparse
import os
from collections import Counter
from pathlib import Path
from statistics import median
from time import process_time
from unittest.mock import patch

import numpy as np

from . import (tt462_streak_witness as witness, tt546_install as roi,
               tt562_rehearsal_course as historical, tt568_fixed_lineage as lesson)
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT=Path('artifacts/tt568_full_streaks')
PLAN=ROOT/'protocol.json';RESULT=ROOT/'results.json'
SEED=5689717
S=lesson.S
ROLES=('tt553','paired','absolute')


def check():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('Changed TT568 frozen readouts, old court or fresh roster')
    return p


def seal():
    if PLAN.exists():return check()
    cap=lesson.check();checkpoint=_read(lesson.MODEL);evidence=lesson.ROOT/'held-results.json'
    report=_read(evidence)
    if not checkpoint['advance'] or report['model']!=_hash(lesson.MODEL):raise ValueError('No exact direct authority checkpoint')
    if sum(not r['old_paid'] and r['test']['paired']['target']['powered'] for r in report['rows'])!=2:
        raise ValueError('Physical reached-state direct replacement did not rescue both missed trials')
    old=historical.check();deny={r['id']for k in ('fit','held')for r in cap[k]}
    ranked=[]
    for w in lesson.WIDTHS:
        candidates=[r for k in ('validation','repeat','search') for r in old['old'][k]
                    if r['id'] not in deny and r['width']==w and r['n']>=2 and
                    not {q['card']['id']for q in _read(Path(r['source']))['points']}&deny]
        sentinel=max(candidates,key=lambda r:r['n'])
        chosen=sorted((r for r in candidates if r!=sentinel),key=lambda a:digest_json([SEED,'old',a['id']]))[:5]
        if len(chosen)!=5:raise ValueError('Not enough release-disjoint old paid tests')
        ranked.append([sentinel,*chosen])
    retain=[x for row in zip(*ranked,strict=True)for x in row]
    with (patch.object(historical,'ROOT',ROOT),patch.object(historical,'SEED',SEED),
          patch.object(historical,'NEW',{'fresh':24})):
        decks,n=historical.fresh_decks()
    pins={str(x):_hash(x) for x in (Path(__file__),Path(lesson.__file__),lesson.PLAN,lesson.MODEL,evidence,
           lesson.P.TRAIN,Path(lesson.P.__file__),historical.PLAN,historical.ROOT/'parity.json',
           Path(roi.__file__),Path(roi.ROI.__file__),S.V.CAM_CHECKPOINT,Path(S.C.NEAR.local.partner.__file__),
           *[Path(r['source'])for r in retain])}
    p=dict(schema='tt568-frozen-autonomous-current-response-prospective-streaks',seed=SEED,registries=n,pins=pins,
           deck=decks['fresh'],old=retain,older_origins=old['origins'],
           entrant='No refit: use exact paired and absolute matrices that physically played the independent TT568 received-ball '
                   'tests. At the same ordinary public phase-zero incoming cue used in those tests the matrix '
                   'is armed for that receive; outward optical motion disarms it. This applies naturally to every '
                   'receive including the opening from a fresh serve. The same instantaneous TT568 residual law, '
                   'joint rails, optical band and current TT553 reference apply. No restored motion root, teacher, '
                   'pulse, enrolled-receipt ID, native contact, scoring cue or hidden future is passed in.',
           examination='All 24 genuinely unused measurable releases with distinct continuation reserve, 12 per '
                       'width, original TT553, exact paired feedback, and exact same-data absolute feedback. '
                       'Full naturally carried points; no-feed and genuine winners preserve standard rules. '
                       'TT546 public 30 Hz ROI, with original TT553 full native signed/event parity on '
                       'held archived old controls. Twelve historically paid full TT553 continuations, six per '
                       'width, including longest available actual TT553 at each width, test retention. '
                       'All lower/censored results remain in ledger and no pose/action parameters are searched.',
           witness='After complete fresh/retention results, independently reissue the first genuinely new exact '
                   'paired powered rescue in sealed order, else highest genuinely completed uninterrupted paired '
                   'rally with a paired advantage, else its greatest observed gain. Action-only native replay '
                   'on actual original card, shot, controls and all actual point transitions, without new training. '
                   'No extra score is assigned to outcome-selected reproduction.')
    ROOT.mkdir(exist_ok=True);_write(PLAN,p);return p


class Autonomous:
    """The received-ball evaluator is not present in this continuous public actor."""
    def __init__(self,weights):
        self.base=lesson.P.Player('learned');self.W=None if weights is None else np.asarray(weights)
        self.clock=None if self.W is None else lesson.R.rails.stock.Player('phased')
        self.enabled=False;self.prev=None;self.t=0;self.first=None;self.n=0;self.cues=0;self.time=0.

    @property
    def onsets(self):return self.base.onsets
    @property
    def fallback(self):return self.base.fallback
    @property
    def cpu(self):return self.base.cpu+self.time

    def command(self,x,q,ref,stride,lo,hi):
        u=self.base.command(x,q,ref,stride,lo,hi)
        if self.W is None:return u
        now=process_time();self.clock.command(x,q,ref,stride,lo,hi)
        if x is not None:
            if x[4]>.85:self.enabled=False
            if self.clock.prior.age==0 and x[4]<-.85 and not self.enabled:
                self.enabled=True;self.cues+=1
        v=lesson.direct(self.W,x,q,ref,stride,lo,hi,u,q if self.prev is None else self.prev) if self.enabled else u
        z=float(max(abs(v-u)))
        if z>0. and self.first is None:self.first=self.t
        self.n+=int(z>=.025);self.prev=q.copy();self.t+=1;self.time+=process_time()-now
        return v


def episode(c,shot,j,count,W):
    learner=Autonomous(W)
    with roi.installed(enabled=True) as modes,patch.object(historical.H.live,'Player',lambda _:learner):
        f=historical.H.live.point(c,shot,'learned',j,count)
    f['roi_counts']=dict(modes[0].camera.count)
    f['response']=dict(opening_clock=learner.first,changed_clocks=learner.n,enabled_cues=learner.cues)
    return f


def context(p,stage,i):
    if stage=='fresh':return p['deck'],i,p['deck']['assessment'][i]['id']
    q=p['old'][i];return p['older_origins'][q['key']],q['original_index'],q['id']


def path(stage,i,role):return ROOT/f'{stage}-{i:02}-{role}.json.gz'


def active(stage):return ROLES if stage=='fresh' else ROLES[:2]


def play(core,part,parts):
    p=check();m=_read(lesson.MODEL);finger=_hash(PLAN);S.C.worker([core])
    for stage,n in (('fresh',24),('retention',len(p['old']))):
        role_order=active(stage)
        for i in range(n):
            if (i//2)%parts!=part:continue
            d,k,release=context(p,stage,i);j=i%len(role_order)
            for role in (*role_order[j:],*role_order[:j]):
                f=path(stage,i,role)
                z=_read(f) if f.exists() else dict(protocol=finger,role=role,stage=stage,index=i,complete=False,points=[],returns=0)
                if any(z[n]!=v for n,v in (('protocol',finger),('role',role),('stage',stage),('index',i))):raise ValueError('Different full-point run')
                if z.get('native_censored'):continue
                S.match.verify_stream(z,d,k)
                while not z['complete']:
                    n=len(z['points']);c,shot=S.match.serve(d,k,n)
                    one=episode(c,shot,n,z['returns'],None if role=='tt553' else m[role])
                    z['points'].append(one)
                    if one['reason']=='timeout':z['native_censored']=True;_write(f,z);break
                    z.update(returns=one['closing_count'],complete=one['reason']=='arm_fault')
                    S.match.verify_stream(z,d,k);_write(f,z)
                if stage=='retention' and role=='tt553' and z['complete']:
                    old=_read(Path(p['old'][i]['source']))
                    for k0 in ('actions','events','placements'):
                        if digest_json([q[k0]for q in z['points']])!=digest_json([q[k0]for q in old['points']]):
                            raise ValueError(f'Signed previous TT553 world did not repeat on {release}')
                print('TT568 full',stage,i,release,role,z['returns'],z['complete'],
                      sum(q['response']['changed_clocks']for q in z['points']),flush=True)


def read_panel(p,stage,n):
    out=[]
    for i in range(n):
        d,k,id_=context(p,stage,i);z={r:_read(path(stage,i,r))for r in active(stage)}
        for q in z.values():
            if q['complete']:S.match.verify_stream(q,d,k)
            elif not q.get('native_censored'):raise ValueError('Physical comparison is not yet finished')
        c=d['assessment'][k];roles={}
        for role,g in z.items():
            a=[v for q in g['points'] for v in rally_outcomes(q['events'])]
            roles[role]=dict(earned=g['returns'] if g['complete'] else None,received=len(a),powered=sum(q['powered']for q in a),
                opening=None if not a else a[0]['legal'],points=len(g['points']),max_single=max(len(q['counted_times'])for q in g['points']),
                reasons=dict(Counter(q['reason']for q in g['points'])),phys_s=sum(q['physical_s']for q in g['points']),
                cpu_s=sum(q['point_cpu_s']for q in g['points']),changed=sum(q['response']['changed_clocks']for q in g['points']))
        pairs={role:historical.H.live.match_pair(z['tt553'],g) for role,g in z.items() if role!='tt553' and g['complete'] and z['tt553']['complete']}
        out.append(dict(id=id_,index=i,width=c['exposure'],roles=roles,pairs=pairs))
    return out


def summary(a,role):
    b=[q['roles'][role]for q in a];v=[z['earned']for z in b if z['earned'] is not None]
    return dict(n=len(v),scores=v,total=sum(v),median=None if not v else median(v),zeros=v.count(0),best=max(v,default=0),
                ge5=sum(x>=5 for x in v),ge10=sum(x>=10 for x in v),ge30=sum(x>=30 for x in v),ge100=sum(x>=100 for x in v),
                first_playable_miss=sum(z['opening'] is False for z in b),first_paid=sum(z['opening'] is True for z in b),
                max_unbroken=max(z['max_single']for z in b),powered=sum(z['powered']for z in b),
                actual_received=sum(z['received']for z in b),cpu_s=sum(z['cpu_s']for z in b),phys_s=sum(z['phys_s']for z in b))


def report():
    p=check();data={}
    for stage,n in (('fresh',24),('retention',12)):
        x=read_panel(p,stage,n)
        data[stage]=dict(rows=x,metrics={r:dict(all=summary(x,r),
            widths={w:summary([q for q in x if q['width']==w],r)for w in lesson.WIDTHS})for r in active(stage)})
    out=dict(protocol=_hash(PLAN),model=_hash(lesson.MODEL),**data)
    _write(RESULT,out);print({k:{r:v['all'] for r,v in a['metrics'].items()}for k,a in data.items()},flush=True)


def reissue(core):
    os.sched_setaffinity(0,{core});p=check();q=_read(RESULT);rows=q['fresh']['rows']
    pairs=[r for r in rows if 'paired' in r['pairs']]
    exact=next((r for r in pairs if any(x['legal']==[False,True] and x['answered'][1] for x in r['pairs']['paired']['exact_receipts'])),None)
    witness100=next((r for r in pairs if r['roles']['paired']['max_unbroken']>=100),None)
    r=witness100 or exact or max(pairs,key=lambda a:(a['roles']['paired']['max_unbroken'],a['pairs']['paired']['paired_delta']))
    reason='100+ true continuous' if witness100 else 'first exact newly powered arrival' if exact else 'best uninterrupted new paired point'
    out=[];ready=_read(S.C.NEAR.source.PLAN)['ready']
    with (S.C.speed.fast_court(),witness.court(ready) as (a,cad),S.C.NEAR.local.partner.enabled([]),
          patch.object(S.M.C.core,'draw',S.C.plan.DRAW)):
        for mode in ('tt553','paired'):
            f=path('fresh',r['index'],mode);z=_read(f);count=0;s=[]
            for v in z['points']:
                g=witness.replay_point(a,cad,v,mode);count=witness.validate_record(g,v,count)['closing']
                if not g['clearance']['clear']:raise ValueError('Native replay has a clearance failure')
                s.append(g)
            if count!=z['returns']:raise ValueError('Independent native complete streak does not match')
            out.append(dict(role=mode,source=str(f),sha256=_hash(f),returns=count,points=s))
    _write(ROOT/'signed-witness.json.gz',dict(protocol=_hash(PLAN),results=_hash(RESULT),case=r['id'],
                                           reason=reason,native=out,near_actor=False,stereo=False))
    print('TT568 exact independent signed replay',r['id'],reason,[z['returns']for z in out],flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('task',choices=('seal','play','report','reissue'))
    a.add_argument('--core',type=int,default=3);a.add_argument('--part',type=int,default=0);a.add_argument('--parts',type=int,default=3)
    o=a.parse_args()
    if o.task=='seal':seal();print(_hash(PLAN),flush=True)
    elif o.task=='play':play(o.core,o.part,o.parts)
    elif o.task=='reissue':reissue(o.core)
    else:report()
