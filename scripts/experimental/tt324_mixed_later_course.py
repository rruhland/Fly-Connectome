"""Teach ordinary FIFO by changing physically sampled later replies, preserving full points."""
from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import (tt287_ordinary_cell_learning as g, tt314_low_course as reference,
               tt316_native_driver as driver, tt317_left_low_transfer as left)
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt31_curriculum import card
from .tt31_ready import centered
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt324_mixed_later_course')
PLAN=ROOT/'protocol.json'
COMMISSION=ROOT/'later-commission.json.gz'
BOUNDARY=ROOT/'course-boundary.json'
SOURCE=reference.SOURCE
BASE=reference.tape('live')
FROZEN=reference.tape('frozen')
OP=g.opponent
FIRST=reference.commission
ORDINARY=FIRST.ORDINARY
LEFT=left.menu
SEED=324021226
DT=1./60.
N=12
RANGE=(-1.40,-1.55)
X={'left':(-.45,-.24),'middle':(-.24,.24),'right':(.24,.45)}
STARTS_COMMISSION=6
CAP=g.CAP


def mode(c,leg):
    if not leg:return 'right_opening'
    u=np.random.default_rng([c['reply_seed'],leg,SEED,81]).random()
    return 'left' if u<.40 else 'right' if u<.80 else 'ordinary'


def wing_menu(c,leg,side,fallback=True):
    original=ORDINARY(c,leg,fallback)
    rng=np.random.default_rng([c['reply_seed'],leg,SEED,217]);targets=[]
    for j in range(3):
        aim=rng.uniform(FIRST.LOW,FIRST.HIGH)
        if side=='left':aim[0]*=-1.
        targets.append(dict(rank=j,sector=side,stratum=f'tt324-low-{side}',target=aim.tolist()))
    return targets+original[3:]


def menu(c,leg,fallback=True,*,first=True,force=None):
    if not leg:
        return FIRST.menu(c,leg,fallback) if first else ORDINARY(c,leg,fallback)
    side=force if force else mode(c,leg)
    return ORDINARY(c,leg,fallback) if side=='ordinary' else wing_menu(c,leg,side,fallback)


def replaymenu(c,leg,fallback=True):
    return menu(c,leg,fallback,first=False)


def strict(z):
    if z is None or not RANGE[1]<=z[1]<=RANGE[0] or z[2]>=1.:
        return None
    return next((k for k,(a,b) in X.items() if a<=z[0]<=b),None)


def witnessed(path):
    return {k:cert for k,b in X.items() if (cert:=FIRST.through(path,dict(depth=RANGE,x=b,z_max_exclusive=1.))) is not None}


def low_label(o,certs):
    h=o['near_contact']; touch=strict(h['ball']) if h else None
    wings=[k for k,v in certs.items() if v['low'] and v['right']]
    return dict(strict_contact=touch,strict_full_low=wings,
                contact_censors_remaining_depth=bool(h and not certs and h['ball'][1]>RANGE[1]),
                low_overlap=touch or (wings[0] if wings else None))


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['pins'].items()):
        raise ValueError('TT324 frozen measurements, old check or methods changed')
    return p


def seal():
    if PLAN.exists():return checked()
    p=reference.checked(reference.PLAN);h=reference.checked(reference.HELD_PLAN); z=reference.ordinary.seal(); early=_read(FROZEN)
    end=_read(BASE); left_p=_read(left.ROOT/'assessment-plan.json');
    if len(p['practice'])!=N or p['practice']!=early['cards'] or p['practice']!=end['cards']:
        raise ValueError('Need both exact archived teaching histories on the same fixed 12 starts')
    chosen=[]
    for c,r in zip(early['cards'],early['rows'],strict=True):
        d=r['placements']['delivered'];req=r['placements']['requested']
        if not d or not d[0]['near_landed'] or len(req)<2:continue
        prev=next(e for e in r['events'] if e['kind']=='legal_return' and e['side']==1 and e['time']>d[0]['near_bounce']['time'])
        chosen.append(dict(card=c,shot=r['shot'],recorded_paid_first=prev,opening=arrival(r['events'],d[0]),
                          next_request_s=req[1]['time_s'],full_prefix_controls=int(np.ceil(prev['time']/DT-1e-8))))
        if len(chosen)==STARTS_COMMISSION:break
    if len(chosen)!=STARTS_COMMISSION:
        raise ValueError('Insufficient fixed legally fed later commission states')
    raw=FIRST.pool.measured_launches(g.FEEDS); _,_,used,denied,bounds,_=FIRST.pool.reference.candidate_pool()
    for f in g.manifests(before=324):
        for y in g.fresh.records(_read(f)):
            i=y.get('id',y.get('release'))
            if i in raw:denied.add(i)
            used.update(y[k] for k in ('seed','reply_seed') if isinstance(y.get(k),int))
    rng=np.random.default_rng(SEED); eligible=[i for i in FIRST.pool.eligible(raw,denied,bounds) if i%16==4]
    ids=rng.choice(eligible,8,replace=False)
    def seed():
        while (n:=int(rng.integers(1,2**30))) in used:continue
        used.add(n);return n
    offers=[dict(card(int(i),'full',j,seed()),opening='random',profile='reach',reply_seed=seed()) for j,i in enumerate(ids)]
    phases={'right':dict(assessment=h['assessment'],shots=h['shots'],mode='right_first'),
            'left':dict(assessment=left_p['assessment'],shots=left_p['shots'],mode='left_first'),
            'ordinary':dict(assessment=z['assessment'],shots=z['shots'],mode='ordinary'),
            'mixed':dict(assessment=offers,shots={str(i):FIRST.pool.rotate(raw[int(i)]) for i in ids},mode='mixed_later')}
    basis={'right':{'entry':reference.tape('held-before'),'whole':reference.tape('held-after')},
           'left':{'entry':left.ROOT/'before.json.gz','whole':left.ROOT/'after.json.gz'},
           'ordinary':{'entry':reference.ordinary.tape('before'),'whole':reference.tape('ordinary-after')}}
    refs=[reference.PLAN,reference.HELD_PLAN,reference.ordinary.PLAN,left.ROOT/'assessment-plan.json',SOURCE,g.weights(SOURCE),
          BASE,g.weights(BASE),FROZEN,Path(__file__),Path(FIRST.__file__),Path(left.__file__),Path(OP.__file__),
          OP.ATLAS,OP.ROUTES,*OP.OFFER_SOURCES,g.FEEDS,g.MP.BANK,g.COURSE.OPTIC,
          Path(driver.__file__),Path(driver.__file__).with_name('tt316_exact_far_drive.cpp'),
          reference.COMMISSION,reference.TT315/'practice.json.gz',left.ROOT/'practice.json.gz',
          *[k for pair in basis.values() for k in pair.values()]]
    out=dict(schema='tt324-iid-mixed-later-physical-teacher-v1',practice=p['practice'],assessment=p['practice'],shots=p['shots'],
             cap=CAP,ready=p['ready'],initial=p['start_signature'],commission_cases=chosen,assessments=phases,
             baselines={k:{r:str(f) for r,f in v.items()} for k,v in basis.items()},
             pins={str(f):_hash(f) for f in refs},weights={'left':.4,'right':.4,'ordinary':.2},
             expected_both_wings_commission='Six independent fixed TT314 legally scored first before the later far stroke. '
                  'Replay both components from the same prior attained arm/ball history. After the common legal '
                  'preceding own payment keep its actual reference fixed; measure the next independently powered '
                  'legal flight, reach evidence and possible contact censoring. Require >=2 independently verified '
                  'genuinely low later offers per requested wing. No learning, continuation score or cohort substitution.',
             training='All twelve original TT314 independently measured full starts with identical low-right '
                      'openings and unchanged 768 FIFO learner. Starting after leg zero, independently select left '
                      'low (.40), right low (.40) or unchanged ordinary wide (.20) from a fixed leg-keyed draw. '
                      'The first three ordinary portfolio slots become existing wing-supported continuous targets '
                      'when a teaching profile is sampled. Keep all existing fallback options from slot 3 onward. '
                      'No changed native actuator, reach or legal rule, no extra candidate budget, no learning write '
                      'filter. Every actual natural game finishes, faults, or reaches the original 240-return '
                      'safety limit. No early quota stop, practice repeats, new approaches, or altered held opponent.',
             promotion='This is geography not a representative ordinary draw distribution. After the six-pair '
                       'commission clears, test the attained learner on all known low-right (16), low-left (6), '
                       'and ordinary TT307 (8) full points against exact known banks; magnitude and per-start paired '
                       'uncertainty are descriptive. Only open 8 fresh unfiltered paired mixed-law full games if '
                       'each taught side had >=4 actual later low opportunities across >=3 independent training '
                       'starts and >=2 such paid receptions, and each held wing preserves entry and ordinary-'
                       'practice answered opening counts with >=1 matched previous miss converted vs whole TT314 '
                       'and no matched previously paid loss vs entry. Ordinary held median may not fall below '
                       'either archived control. No ranking by longest point.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,out)
    print('TT324 sealed',len(p['practice']),[v['card']['id'] for v in chosen],{k:len(v['assessment']) for k,v in phases.items()},flush=True)
    return out


class Trace(reference.BASE_TRACE):
    def result(self,placements,events):
        d=super().result(placements,events)
        for r,o in zip(d,placements['delivered'],strict=True):
            path=reference.timed_path(self,o,events); packs=witnessed(path);touch=o['near_contact'];
            select=r['selection']; w=r['exact_new_cell'] or r['physical_new_cell']
            if select is not None and 'cell' not in select:
                w=OP.old.atlas().screen(path,select['sector'])
            if w:
                primary=w['state'][1:4]
            elif touch:
                primary=touch['ball']
            elif r['all_independent_cells']:
                first=min(r['all_independent_cells'],key=lambda q:(q['state'][0],q['cell'],q['program']))
                primary=first['state'][1:4]
            else:
                primary=None
            r['tt324']=dict(**low_label(o,packs),complete_depth=packs,
                             contact_center=touch['ball'] if touch else None,primary=primary,
                             recorded_pre_contact_state=path[-1,:7].tolist() if len(path) else None,
                             actual_timed_or_contact=bool(w or touch or r['all_independent_cells']))
        return d


def commission():
    p=checked();docs=_read(FROZEN); found={r['shot']['id']:r for r in docs['rows']};rows=[]
    for v in p['commission_cases']:
        c=v['card'];r=found[c['id']];o=r['placements']['delivered'][0]; limit=v['full_prefix_controls']
        for wing in ('left','right'):
            def scoped(c,leg,fallback=True):
                return menu(c,leg,fallback,force=wing) if leg==1 else FIRST.menu(c,leg,fallback)
            with patch.object(OP,'portfolio',scoped),driver.enabled(),centered(p['ready']),closing(OP.arena()) as a:
                a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed']); trace=Trace(a);q0=process_time(); issued=[]
                with patch.object(a,'_contacts',trace.capture):
                    for j in range(a.max_steps):
                        u=r['actions'][j] if j<limit else np.zeros(a.action_size)
                        _,_,done,timed,_=a.exchange(u,np.zeros(5));issued.append(list(u))
                        # Let the later delivery actually finish or touch, not a timeout chosen by height.
                        if done or timed:break
                positions=a.point_placements();events=a.events
                if not positions['delivered'] or arrival(events,positions['delivered'][0])!=v['opening'] or digest_json(v['recorded_paid_first']) not in {digest_json(e) for e in events}:
                    raise ValueError('Commissioning did not preserve the original first ball and preceding own legal feed')
                for request in positions['requested']:
                    if request['portfolio']!=scoped(c,request['leg']):
                        raise ValueError('Changed physical later portfolio')
                physical=trace.result(positions,events); v2=next((w for w in physical if w['leg']==1),None)
                if v2 and not v2['tt324']['actual_timed_or_contact']:
                    raise ValueError('Later delivered ball lacks independent timed patch or real hand contact')
                rows.append(dict(id=c['id'],card=c,shot=r['shot'],forced_component=wing,exact_previous_paid=True,
                                recorded_reference_prefix_controls=limit,positions=positions,events=events,actions=issued,
                                native_score=audit(events,opening_side=1),later=v2,pair_cpu_s=process_time()-q0))
                _write(COMMISSION,dict(protocol=_hash(PLAN),complete=False,rows=rows))
                print('TT324 later commissioner',c['id'],wing,v2 and v2['tt324']['low_overlap'],flush=True)
    summary={k:sorted({r['id'] for r in rows if r['forced_component']==k and r['later'] and r['later']['tt324']['low_overlap']==k})
             for k in ('left','right')}
    _write(COMMISSION,dict(protocol=_hash(PLAN),complete=True,cases=summary,opens=all(len(v)>=2 for v in summary.values()),rows=rows))
    print('TT324 later commissioner gate',summary,flush=True)


def path_for(stage, role=None):
    return ROOT/(('live' if stage=='live' else f'{stage}-{role or "trained"}')+'.json.gz')


def run(stage,role=None):
    p=checked();live=stage=='live'; commission_=_read(COMMISSION)
    if not commission_['complete'] or not commission_['opens'] or commission_['protocol']!=_hash(PLAN):
        raise ValueError('Two-side actual later exposure gate is closed')
    setup=p if live else p['assessments'][stage]; cards=p['practice'] if live else setup['assessment']
    if not live:
        d=_read(BOUNDARY)
        if not d['complete'] or d['tape']!=_hash(path_for('live')):
            raise ValueError('Held bank is not the final achieved actual state')
    bank=SOURCE if live or role=='entry' else BASE if role=='whole' else path_for('live')
    if stage=='mixed' and not _read(ROOT/'results.json')['open_mixed']:
        raise ValueError('No ordinary/low breadth gate for independent mixed enrolment')
    profile={'live':menu,'left':LEFT,'right':FIRST.menu,'ordinary':ORDINARY,'mixed':replaymenu}[stage]
    out=path_for(stage,role); plan=PLAN if live else ROOT/(f'{stage}-plan.json')
    if not live:
        f=dict(setup,parent=_hash(PLAN),cap=p['cap'],complete_n=len(cards))
        if plan.exists() and _read(plan)!=f:raise ValueError('Fixed held assignment changed')
        if not plan.exists():_write(plan,f)
    def measured(path):
        if Path(path)!=g.FEEDS:raise ValueError('Wrong pinned measured source')
        return {int(k):v for k,v in setup['shots'].items()}
    outer=g.MP.play
    def proof(*a,**kw):
        r=outer(*a,**kw); c=a[7]
        if any(x['portfolio']!=profile(c,x['leg']) for x in r['placements']['requested']):
            raise ValueError('A later native request used an unsealed target law')
        home={x['card']['id']:x['incoming_sha256'] for x in reference.checked(reference.PLAN)['first']}
        if live and (not r['placements']['delivered'] or arrival(r['events'],r['placements']['delivered'][0])!=home[c['id']]):
            raise ValueError('TT324 later teacher changed the physical first receipt')
        return r
    with (patch.object(g.MP,'measured_launches',measured),patch.object(g.MP,'play',proof),
          patch.object(g,'FORKS',()),patch.object(g,'checked',lambda:p|dict(dose=10**8,min_practice_starts=N)),
          patch.object(g.active,'Trace',Trace),patch.object(OP,'portfolio',profile),driver.enabled()):
        g.evaluate(role=f'tt324-{stage}-{role or "trained"}',plan=plan,path=out,source=bank,draw_count=len(cards),live=live)
    docs=_read(out)
    if (docs['cards']!=cards or len(docs['rows'])!=len(cards) or docs['carry_sha256']!=_hash(bank)
            or docs['checkpoint_sha256']!=_hash(g.weights(out)) or docs['plan_sha256']!=_hash(plan)):
        raise ValueError('Wrong end banking, or incomplete played course')
    if live:
        point_state=p['initial']
        for r in docs['rows']:
            if r['memory']['before']!=point_state:
                raise ValueError('Interrupted ordinary learning state')
            point_state=r['memory']['after']
        _write(BOUNDARY,dict(protocol=_hash(PLAN),tape=_hash(out),bank=_hash(g.weights(out)),
                             final=point_state,complete=True,actual_starts=len(cards)))
    return docs


if __name__=='__main__':
    q=ArgumentParser(description=__doc__);q.add_argument('stage',choices=('seal','commission','live','right','left','ordinary','mixed'))
    q.add_argument('role',choices=('trained','entry','whole'),default='trained',nargs='?');k=q.parse_args()
    if k.stage=='seal':seal()
    elif k.stage=='commission':commission()
    else:run(k.stage,k.role if k.stage=='mixed' else None)
