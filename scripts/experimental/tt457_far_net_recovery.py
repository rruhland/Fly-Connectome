"""Versioned far-only recovery for a faster lawful forward net deflection."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing,contextmanager,nullcontext
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt381_joint_height_opponent as law
from . import tt444_conditional_prior as T
from . import tt448_checkpoint_continuation as previous
from .tt19_view_full_game import digest_json
from .tt29_partner import _drive
from .tt29_partner_fast import NetRescuePracticePartner as Native
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes

ROOT=Path('artifacts/tt457_far_net_recovery');PLAN=ROOT/'protocol.json'
ART=Path('artifacts');C,MP=T.C,T.MP
ORIGINAL=Native.advance
NEW_PROFILE='tt457-far-net-forward-recovery-v1'
SOURCES={
    'tt444':ART/'tt444_conditional_prior/held-frozen.json.gz',
    'tt448':previous.ROOT/'held-previous.json.gz',
    'tt411':ART/'tt411_central_course/held-final.json.gz',
    'ordinary':law.ROOT/'ordinary.json.gz',
    'mixed':law.ROOT/'mixed.json.gz',
}
CASES=(('tt444',14209,'later_forward_clip'),('tt411',13098,'later_forward_clip'),
       ('tt448',8232,'opening_slow_clip'),('ordinary',4377,'opening_endline'),
       ('tt444',3665,'no_feed_net_own_half'),('ordinary',5385,'no_feed_double_hit'),
       ('tt411',12138,'later_far_fault'),('mixed',11913,'protected_high_and_low'),
       ('ordinary',4361,'protected_ordinary_full'),('tt448',15000,'protected_compact_full'))


@contextmanager
def forward_net(audit):
    """Keep every initial solve, fallback, target, motor and referee unchanged."""
    attempted={}
    def adapt(self):
        a=self.arena;pending=self.pending_net
        ORIGINAL(self)
        y=float(a.ball[1]);v=float(a.velocity[1]);now=float(a.data.time)
        key=(id(self),self.reception,int(getattr(a,'launches',0)))
        if (pending and not self.pending_net and self.stroke is None and a._last_hitter==1 and
            self.reception==a.contacts and abs(y)<.10 and 1.45<=v<=2.80 and key not in attempted):
            attempted[key]=True;before=len(self.reports)
            # Existing short-stroke shape and same physical target certification.
            self._rescue()
            established=self.stroke is not None
            audit.append(dict(leg=len(self.requests)-1,time=now,post_net_vy=v,near_net_position=y,
                              accepted=established,reports=self.reports[before:].copy()))
            if established:
                q=a.data.qpos[self.qpos:self.qpos+7];dq=a.data.qvel[self.qvel:self.qvel+6]
                _drive(a.data.xfrc_applied[self.body],q,dq,now,self.impact.dt,self.stroke,self.home,self.home_quat)
    with patch.object(Native,'advance',adapt):yield


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=v for k,v in p['pins'].items()):raise ValueError('Changed archived action or opponent transport')
        return p
    files=[*SOURCES.values(), Path(__file__), Path(law.__file__),T.PLAN,previous.PLAN, C.core.ATLAS,
           Path(C.core.__file__),Path(law.OP.__file__)]
    p=dict(schema=NEW_PROFILE,cases=CASES,pins={str(f):_hash(f) for f in files},
           treatment='The existing far short-stroke rescue starts from the actual forward separation from the net on additional '
                     'moderately paced arrivals if no intact stroke exists. Only in the disjoint velocity band [1.45,2.80] m/s, '
                     'one try per physical reception. No new target choice/ball/placement, no physics, limits, authority or '
                     'near-side controller changed. The original short rescue for slow clips still runs unchanged.',
           advance='Compare actual paired archived physical control and early native events at all assigned cases. New real far '
                   'legal replies require the same earlier actual earned near return, old requests and body laws; retain original '
                   'successful mixed-height point, ordinary and compact controls byte-identically, and no-feed controls. Open '
                   'a small independent complete-point test only with at least one verified new real far legal reply and no lost '
                   'old legal trajectories on protected points.')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p);return p


def info(scope,i):
    data=_read(SOURCES[scope]);row=next(w for w in data['rows'] if w.get('id',w.get('shot',{}).get('id'))==i);p=row['placements'];c=p['card'];
    if scope=='tt444':shot=T.seal()['decks']['held']['shots'][str(i)];ready=_read(T.b.SOURCE)['ready']
    elif scope=='tt448':shot=previous.seal()['decks']['held']['shots'][str(i)];ready=_read(T.b.SOURCE)['ready']
    else:shot=row['shot'];ready=data['ready']
    return row,c,shot,ready


@contextmanager
def world(scope,ready):
    wide=scope in ('ordinary','mixed')
    ctx=law.coach(law.draw,Counter()) if scope=='mixed' else nullcontext()
    speed=law.h.old.base.native.driver.enabled() if wide else C.speed.enabled()
    central=patch.object(C.core,'draw',T.b.draw if scope in ('tt444','tt448') else C.central_draw) if not wide else nullcontext()
    arm=law.OP if wide else C.core
    with ctx,speed,central,MP.centered(ready),closing(arm.arena()) as a:yield a


def local_stats(a,archive):
    out=a.point_placements();e=json.loads(json.dumps(a.events))
    k=[z for z in e if z['kind']=='legal_return' and z['side']==-1];f=[z for z in e if z['kind']=='legal_return' and z['side']==1];old=archive['events']
    old_pay=[z for z in old if z['kind']=='legal_return' and z['side']==1];r=rally_outcomes(e)
    return dict(return_ledger=r,own_legal=len(r) and sum(z['legal'] for z in r) or 0,far=len(k),e=e,p=out,
                source_own_preserved=f[:len(old_pay)]==old_pay,point=e[-1]['kind']=='point',
                score=MP.audit(e,opening_side=1),reports=a.partner.reports.copy())


def pair(scope,i,cut):
    src,c,shot,ready=info(scope,i); rows=[];expected=src['events'];orig_far=src['placements']['delivered'];req=src['placements']['requested'];
    with world(scope,ready) as a:
        for role in ('base','new'):
            a.launch(shot,card=c);a.partner.reset(seed=c['seed']);report=[];begin=process_time()
            with forward_net(report) if role=='new' else nullcontext():
                for j,u in enumerate(src['actions']):
                    z=a.exchange(u,MP.FAR_COMMAND)
                    if any(e['kind']=='legal_return' and e['side']==-1 for e in z[-1]['events']) and len(a.point_placements()['delivered'])>len(orig_far):break
                    if z[2] or z[3]:break
            r=local_stats(a,src);r.update(cpu_s=process_time()-begin,actual_overrides=report,issued_clocks=j+1,role=role)
            old=r['p']['requested'][:len(req)]
            if len(old)!=len(req) or any(x['target']!=y['target'] or x.get('portfolio')!=y.get('portfolio') for x,y in zip(old,req,strict=True)):
                raise ValueError('Incoming receipt or independent request law changed')
            if role=='base' and r['e']!=expected:
                mismatch=next((k for k,(f,b) in enumerate(zip(r['e'],expected)) if f!=b),-1)
                raise ValueError(f'{scope}/{i} archive stage mismatch events[{mismatch}]')
            if role=='new' and report:
                first=report[0]['time'];pre=[e for e in r['e'] if e['time']<first];pre0=[e for e in expected if e['time']<first];
                if pre!=pre0:raise ValueError('New role changed real prior observed input')
            rows.append(r)
    x,y=rows
    return dict(id=i,scope=scope,test=cut,roles=rows,original_far=x['far'],new_far=y['far'],
                preserved_prior_awards=y['source_own_preserved'],exact_point=x['e']==y['e'] and x['p']==y['p'],
                old_native_sha=digest_json(expected),new_native_sha=digest_json(y['e']))


def run():
    p=seal();f=ROOT/'matched.json.gz';D=_read(f) if f.exists() else dict(plan=_hash(PLAN),rows=[])
    if D['plan']!=_hash(PLAN):raise ValueError('Matched branches from another experiment')
    for scope,i,cut in p['cases'][len(D['rows']):]:
        r=pair(scope,i,cut);D['rows'].append(r);_write(f,D)
        print('TT457 matched',scope,i,r['original_far'],r['new_far'],r['exact_point'],[(z['post_net_vy'],z['accepted']) for z in r['roles'][1]['actual_overrides']],flush=True)
    keep=[z for z in D['rows'] if z['test'].startswith(('protected','no_feed'))];wins=[z for z in D['rows'] if z['new_far']>z['original_far'] and z['preserved_prior_awards']]
    S=dict(plan=_hash(PLAN),physics=_hash(f),wins=[z['id'] for z in wins],protected=[z['id'] for z in keep if z['exact_point']],
           all_controls_preserved=bool(all(z['exact_point'] for z in keep)),
           advancement=bool(wins and keep and all(z['exact_point'] for z in keep)),
           cpu_s=sum(r['cpu_s'] for z in D['rows'] for r in z['roles']))
    _write(ROOT/'matched-results.json',S);print('TT457 results',S,flush=True);return S


if __name__=='__main__':run()
