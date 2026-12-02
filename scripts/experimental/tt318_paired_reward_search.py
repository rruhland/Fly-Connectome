"""Bounded paired actual-reward residual search on certified independent low arrivals."""
from argparse import ArgumentParser, Namespace
from collections import Counter
from contextlib import closing, nullcontext
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import (tt287_ordinary_cell_learning as stock, tt314_low_course as earlier,
               tt316_native_driver as fast, tt318_empirical_basis as bases)
from .tt19_view_full_game import digest_json
from .tt258_matched_receives import arrival
from .tt31_curriculum import card
from .tt4_transfer_trial import _hash, _read, _write

ROOT,DT,EPS=bases.ROOT,bases.TD,bases.EPS
PLAN=ROOT/'protocol.json'
PILOT=ROOT/'pilot.json'
BOUNDARY=ROOT/'reward-update.json'
RESULT=ROOT/'results.json'
OP=bases.teacher.native.op
SOURCE=earlier.SOURCE
SEED=318021226
N_ADD=12
INVITATIONS=24
N_HELD=12
DRILL=3
KINDS=('initial','extra','hold','ordinary')


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['pins'].items()):
        raise ValueError('TT318 sealed training procedure/measurement changed')
    return p


def seal():
    if PLAN.exists():return checked()
    axes=bases.build(); p=earlier.checked(earlier.PLAN); rep=bases.teacher.pool; seed=np.random.default_rng(SEED)
    raw=rep.measured_launches(stock.FEEDS); _,_,old,denied,bounds,_=rep.reference.candidate_pool()
    latest=sorted(stock.manifests(before=318))
    # TT319 is an independent operator; it reuses earlier cohorts rather than
    # this residue class. Deny its already-written reservation too if available.
    extra=Path('artifacts/tt319_focused_practice/protocol.json')
    if extra.exists(): latest.append(extra)
    for f in latest:
        for c in stock.fresh.records(_read(f)):
            ident=c.get('id',c.get('release'))
            if ident in raw: denied.add(ident)
            old.update(c[z] for z in ('seed','reply_seed') if isinstance(c.get(z),int))
    for z in p['first']:
        denied.add(z['card']['id']);old.update(z['card'][m] for m in ('seed','reply_seed'))
    allowed=[i for i in rep.eligible(raw,denied,bounds) if i%16==12]
    ids=seed.choice(allowed,INVITATIONS*2+8,replace=False)
    def rng():
        while (n:=int(seed.integers(1,2**30))) in old:continue
        old.add(n);return n
    c=[dict(card(int(i),'full',j,rng()),opening='random',profile='reach',reply_seed=rng()) for j,i in enumerate(ids)]
    p0=bases.teacher.seal(); windows={k:p0[k] for k in ('depth','x','z_max_exclusive')}
    invites=dict(extra=c[:INVITATIONS],hold=c[INVITATIONS:2*INVITATIONS],ordinary=c[2*INVITATIONS:])
    z=np.tile([0,1],6); seed.shuffle(z);block=list(z);z=np.tile([0,1],6);seed.shuffle(z);block+=list(z)
    pins=(Path(__file__),Path(bases.__file__),bases.BASIS,earlier.PLAN,earlier.ROOT/'frozen.json.gz',SOURCE,
          stock.weights(SOURCE),bases.teacher.PLAN,stock.FEEDS,stock.COURSE.OPTIC,stock.MP.BANK,
          Path(OP.__file__),Path(bases.teacher.__file__),*OP.OFFER_SOURCES,OP.ATLAS,OP.ROUTES,
          Path(fast.__file__),Path(fast.__file__).with_name('tt316_exact_far_drive.cpp'))
    out=dict(schema='tt318-paired-observed-real-pay-1',initial_cases=p['first'],envelope=windows,
             invites=invites,allocated_shots={str(i):rep.rotate(raw[int(i)]) for i in ids},
             no_prior_used_recording_or_seed=True,new_pool_count=len(allowed),
             coordinate_blocks=[int(x) for x in block], plus_first=seed.integers(0,2,24).tolist(),
             blind_angle=float(seed.uniform(0,2*np.pi)),epsilon=EPS,paired_cap=DRILL,
             source_memory=p['start_signature'],pins={str(f):_hash(f) for f in pins},ready=p['ready'],
             gate_authority='Before reward sampling, on the first three fixed opening receipts, physically apply '
                            'one matched pair per mode. Each direction must separate >=10 mm equivalent blade '
                            'position and >=.025 rad measured encoder RMS on >=2 independent starts. End before '
                            'contact or preserve any inadvertent touch solely as censoring, without reward.',
             gate_pilot='Play all 12 old geometry-only (not outcome-selected) independent TT311 exact pairs. '
                        'Open only one additional preallocated 12-pair block if at least eight paired approaches '
                        'actually enact both signs, at least three paid+answered discordances are observed across '
                        'different sources, and at least one coordinate has net response magnitude >=2.',
             gate_update='Train once after both blocks. A literal release-paired answer sign must have at least '
                         'six discordant whole observations total, and the leading coordinate has >=3 concordant '
                         'signs and same recommended sign leaving out any one release. Only an interior coefficient '
                         'fixed before the independent holdout, not a selected tested sign, can advance.',
             exercise='Every exposure is one regulation measured launch per sign, no in-point resets. Common exact '
                      'far feed and same seeds within release, independent draws across releases, sign order randomized. '
                      'No ordinary movement memory writes. The same closed-loop update always adds the data-derived '
                      'low-dimensional rate residual after current ordinary control, never reranks its candidates. '
                      'Recipe may start only from lawful early recent RGB and currently measured actuator state.',
             reward='All physically sampled opening outcomes counted. Reward=1 iff first own legal return is followed '
                    'by an actual legal powered far answer, else zero. Training stops after the answer settles or a '
                    'natural failure. Missing or nonmatching feeds count without fabricated rewards. No hidden camera '
                    'timing, actual native contact location, scored simulation or optical dense reward trains theta.',
             hold='Stationary commission a new low pool only after training support; take the first 12 qualifying '
                  'original measured invitations before any active play, preserving all nonqualifying counts. Test stock, '
                  'learned and preassigned blind equal-norm direction on the full matched points, later ordinary TT273. '
                  'At least two release-distinct new exact true-low answered conversions against both controls, '
                  'and no loss of a stock paid opening, are needed to open the separate complete ordinary TT273 evaluation.')
    _write(PLAN,out)
    print('TT318 sealed',len(allowed),[z['card']['id'] for z in out['initial_cases']],flush=True)
    return out


def commission(kind):
    p=checked()
    if kind not in ('extra','hold'):raise ValueError('Only scoped fresh measured low rosters commissioned')
    parent=PILOT if kind=='extra' else BOUNDARY
    if not _read(parent)['advance']:raise ValueError('Measured gate does not open fresh roster')
    out=ROOT/(f'{kind}-stationary.json.gz'); cal=ROOT/(f'{kind}-qualified.json')
    gate=dict(p['envelope'],cards=p['invites'][kind],shots=p['allocated_shots'],ready=p['ready'])
    records=_read(out)['rows'] if out.exists() else []
    with patch.object(OP,'portfolio',bases.teacher.menu),bases.optic.stock.centered(p['ready']),closing(OP.arena()) as a:
        for c in gate['cards'][len(records):]:
            records.append(bases.teacher.native.play(a,c,gate['shots'][str(c['id'])])); _write(out,dict(plan=_hash(PLAN),kind=kind,rows=records))
    good,bad=earlier.qualified(out,gate)
    selected=good[:N_ADD if kind=='extra' else N_HELD]
    _write(cal,dict(plan=_hash(PLAN),tape=_hash(out),parent=_hash(parent),invited=len(gate['cards']),
                    all_qualifying=good,nonqualifying=bad,selected=selected,
                    authority_to_play=len(selected)>=(N_ADD if kind=='extra' else N_HELD)))
    print('TT318 physical commission',kind,len(good),len(records),flush=True)


def cases(p,kind):
    if kind=='initial':return p['initial_cases']
    if kind=='ordinary':
        return [dict(card=c,shot=p['allocated_shots'][str(c['id'])]) for c in p['invites'][kind]]
    d=_read(ROOT/(f'{kind}-qualified.json'))
    if d['tape']!=_hash(ROOT/(f'{kind}-stationary.json.gz')) or not d['authority_to_play']:
        raise ValueError('Fresh qualification dose not achieved')
    return d['selected']


def schedule(p,kind,role):
    picked=cases(p,kind); settings=[]
    if kind in ('initial','extra'):
        base=0 if kind=='initial' else 12
        for i,v in enumerate(picked):
            d=p['coordinate_blocks'][base+i];order=(1,-1) if p['plus_first'][base+i] else (-1,1)
            for sign in order:
                x=np.zeros(2);x[d]=sign*p['epsilon']
                settings.append(dict(node=v,sign=sign,coordinate=d,theta=x.tolist()))
    else:
        boundary=_read(BOUNDARY);learned=np.asarray(boundary['theta']); phi=p['blind_angle'];
        t=np.zeros(2) if role=='stock' else learned if role=='learned' else np.linalg.norm(learned)*np.array([np.cos(phi),np.sin(phi)])
        settings=[dict(node=v,theta=t.tolist()) for v in picked]
    return settings


class Pulse:
    def __init__(self,arena,rig,modes,theta,stride,lo,hi):
        self.f=bases.cue.BallFlight(arena);self.ik=bases.cue.BladeIK(arena);self.rig=rig
        self.motor=np.asarray(modes)@np.asarray(theta);self.stride,self.lo,self.hi=(np.asarray(x)[:5] for x in (stride,lo,hi))
        self.det=None;self.raw=[];self.earlier={};self.trace=[];self.eligible=[];self.start=None;self.saw_far=False;self.paid=False
        self.end=False;self.cpu=0.

    def ended(self,info):
        for e in info['events']:
            if e['kind']=='legal_return':
                if e['side']==-1:self.saw_far=True
                elif self.saw_far:self.paid=True

    def action(self,t,eye,x,q,reference,stock_action,b):
        start=process_time()
        if self.det is None:
            self.det=eye.tracker.detector
            def tap(im,prior):
                z=self.det(im,prior);self.raw.append(None if z is None else dict(center=z.center.tolist(),clipped=z.clipped));return z
            eye.tracker.detector=tap
        pt,err=bases.optic.stereo_selected(self.raw,self.rig) if len(self.raw)==2 else (None,None)
        self.raw.clear(); e=eye.latest
        if self.start is None and not self.paid and t%2==0 and pt is not None and err<=1.8 and e is not None and abs(e.time-t*DT)<=.002:
            h=bases.projection(self.f,x,b)
            if h is not None:
                old=self.earlier.get(t-2)
                if bases.lawful(h,old):
                    self.start=dict(t=t,eta=float(h[-1]),cue=h.tolist(),q=q[:5].tolist(),ref=reference[:5].tolist())
                self.earlier={t:h}
        result=stock_action
        if self.start is not None and not self.end:
            elapsed=(t-self.start['t'])*DT
            if self.paid or elapsed>self.start['eta']+DT or (elapsed>.08 and pt is not None and x is not None and x[4]>.85):
                self.end=True
            else:
                fallback=np.clip((np.clip(stock_action[:5],self.lo,self.hi)-reference[:5])/self.stride,-.8,.8)
                issued=bases.mix(fallback,self.motor,elapsed,self.start['eta']); desired=reference[:5]+self.stride*issued
                c,n=self.ik.pose(q[:5]);self.trace.append(dict(t=t,q=q[:5].tolist(),p=c.tolist(),n=n.tolist(),u=issued.tolist(),
                                                              stock_u=fallback.tolist(),ref=reference[:5].tolist()))
                if bool(np.any(self.motor)):
                    result=np.r_[desired,np.asarray(stock_action)[5]]
        self.cpu+=process_time()-start
        return result


def active(kind,role='signs'):
    p=checked()
    if not _read(bases.DRY)['actual_body_pass']:
        raise ValueError('No genuine common-state motor authority established')
    if kind=='extra' and not _read(PILOT)['advance'] or kind in ('hold','ordinary') and not _read(BOUNDARY)['advance']:
        raise ValueError('Paired real signal gate is closed')
    if kind=='ordinary' and not _read(RESULT)['opens_ordinary']:
        raise ValueError('No independent actual answered low gain justifies standard full points')
    data=schedule(p,kind,role); cap=DRILL if kind in ('initial','extra') else stock.CAP
    path=ROOT/(f'{kind}-{role}.json.gz'); deck=ROOT/(f'{kind}-{role}-plan.json')
    vals=dict(assessment=[z['node']['card'] for z in data],cap=cap,settings=data,reference=_hash(PLAN),
              method='Only the ordinary frozen actor and direct closed-loop rail-bounded residual.')
    if deck.exists() and _read(deck)!=vals:
        raise ValueError('Actual signed sequence changed')
    if not deck.exists():_write(deck,vals)
    i=len(_read(path)['rows']) if path.exists() else 0
    original=stock.MP.play; model=_read(bases.BASIS)['two_modes']
    def loads(path):
        if Path(path)!=stock.FEEDS:raise ValueError('Wrong physical feeds')
        return {r['node']['card']['id']:r['node']['shot'] for r in data}
    def handle(*args,**kw):
        nonlocal i
        z=data[i];a,rig,stride,lo,hi,c,shot,pl=(args[k] for k in (0,2,3,4,5,7,8,10))
        if c!=z['node']['card'] or shot!=z['node']['shot']:
            raise ValueError('Mismatched direct reward exposure')
        residual=Pulse(a,rig,model,z['theta'],stride,lo,hi); observe=pl.step; exchange=a.exchange
        trace=stock.active.Trace(a)
        def step(t,eye,x,q,r,base):
            desired=observe(t,eye,x,q,r,base)
            return residual.action(t,eye,x,q,r,desired,pl.engine.bounced)
        def act(*b,**kw):
            actual=exchange(*b,**kw);residual.ended(actual[-1]);return actual
        with patch.object(pl,'step',step),patch.object(a,'exchange',act),patch.object(a,'_contacts',trace.capture):
            row=original(*args,**kw)
        after=row['placements']['delivered']; first=after[0] if after else None
        h=arrival(row['events'],first) if first else None
        if z['node'].get('incoming_sha256') and h!=z['node']['incoming_sha256']:
            raise ValueError('A certified incoming physical first ball changed during actual pulse')
        payload=residual.trace; actual=[]
        for x in payload:
            u=np.asarray(row['actions'][x['t']][:5]); prior=np.asarray(x['stock_u'])
            if np.max(abs(u-np.asarray(x['u'])))>1e-10 and bool(np.any(residual.motor)):
                # Native absolute position saturation can reduce the planned residual at a stop.
                x['rail_matched']=False
            if np.max(abs(u-prior))>1e-10:actual.append(x['t'])
        if not bool(np.any(residual.motor)) and actual:raise ValueError('Zero control altered ordinary motion')
        paid=bool(first and first['near_landed']);answered=bool(paid and len(after)>1)
        touch=first['near_contact'] if first else None
        low=bool(touch and touch['ball'][2]<1. and -1.55<=touch['ball'][1]<=-1.40 and .24<=touch['ball'][0]<=.45)
        row['tt278']=trace.result(row['placements'],row['events'])
        row['tt318']=dict(setting=z,start=residual.start,probe_actions=payload,changed_actual_commands=actual,
                          exact_input=h,reward=int(answered),paid=paid,answered=answered,low_actual_touch=low,
                          actual_touch=touch,extra_cpu_s=residual.cpu,role=role,kind=kind)
        i+=1
        print('TT318',kind,role,i,c['id'],z.get('sign'),row['score']['learner'],row['score']['opponent'],
              'commit',len(actual),'R',int(answered),flush=True)
        return row
    with (patch.object(stock.MP,'play',handle),patch.object(stock.MP,'measured_launches',loads),
          patch.object(OP,'portfolio',bases.teacher.menu if kind!='ordinary' else bases.teacher.ORDINARY),
          patch.object(stock,'checked',lambda:vals),patch.object(stock,'CAP',cap),fast.enabled()):
        stock.evaluate(role=f'tt318-{kind}-{role}',plan=deck,path=path,source=SOURCE,draw_count=len(data))
    return _read(path)


def paired(kind):
    p=checked(); path=ROOT/(f'{kind}-signs.json.gz'); d=_read(path); its=schedule(p,kind,'signs')
    if len(d['rows'])!=len(its) or d['cards']!=[x['node']['card'] for x in its]:
        raise ValueError('Incomplete signed practice trajectory')
    receipts=[]
    for k in range(0,len(its),2):
        block=sorted(d['rows'][k:k+2],key=lambda r:r['tt318']['setting']['sign'])
        x,y=[r['tt318'] for r in block];i=x['setting']['node']['card']['id']
        if i!=y['setting']['node']['card']['id'] or x['exact_input']!=y['exact_input']:
            raise ValueError('An allegedly paired release has a different physical incoming')
        def branch(r):
            t=r['tt318'];h=t['actual_touch']
            dep=next((e for e in r['events'] if h and e['kind']=='separation' and e.get('collider')=='learner_racket' and e['time']>=h['time']),None)
            terminal=next((e['kind'] for e in reversed(r['events']) if e['kind'] in ('point','timeout','let')),None)
            return dict(reward=t['reward'],paid=t['paid'],answered=t['answered'],low_touch=t['low_actual_touch'],
                        touch_point=h['ball'] if h else None,departure=dep['velocity'] if dep else None,
                        exposure_awards=[r['score']['learner'],r['score']['opponent']],start=t['start'],
                        changed_commands=len(t['changed_actual_commands']),native_time_s=r['tt243']['native_game_s'],
                        compute_cpu_s=r['runtime_cpu_s'],no_eligible_answer=bool(t['paid'] and not t['answered']),
                        actual_outcome_censored=terminal in ('timeout','let'))
        a,b=[branch(r) for r in block];n=min(len(x['probe_actions']),len(y['probe_actions'])); motion=None
        if n and x['start'] and y['start'] and x['start']!=y['start']:
            raise ValueError('Actions at paired intervention cue have different matched encoder or reference states')
        if n>3:
            X=np.asarray([s['p'] for s in x['probe_actions'][:n]]);Y=np.asarray([s['p'] for s in y['probe_actions'][:n]])
            motion=float(np.max(np.linalg.norm(X-Y,axis=1)))
        arms=bool(a['changed_commands'] and b['changed_commands'] and x['start']==y['start'])
        if arms:
            t=x['start']['t']
            if block[0]['actions'][:t]!=block[1]['actions'][:t]:raise ValueError('Pre-cue controls differ')
        d1=b['reward']-a['reward']
        receipts.append(dict(id=i,coordinate=x['setting']['coordinate'],receipt=x['exact_input'],minus=a,plus=b,
                             matched_both_actuated=arms,encoder_blade_trajectory_difference_m=motion,difference=d1,
                             eligible_measurement=bool(x['exact_input']) and not any(r['actual_outcome_censored'] for r in (a,b))))
    return receipts


def directions(x):
    groups=[]
    for i in range(2):
        q=[r for r in x if r['coordinate']==i and r['eligible_measurement']]
        d=[r['difference'] for r in q];s=sum(d); orig=int(np.sign(s)); stability=bool(orig and all(np.sign(s-v)==orig for v in d))
        groups.append(dict(coordinate=i,paired=len(d),sum=s,mean=float(np.mean(d)) if d else 0.,
                           wins_positive=d.count(1),wins_negative=d.count(-1),ties=d.count(0),
                           sign_stable_to_omitting_any_release=stability,
                           concordant=d.count(orig) if orig else 0,discordant=len(d)-d.count(0)))
    return groups


def report(stage):
    p=checked();out=paired('initial');extra=[]
    if stage=='final':extra=paired('extra')
    data=out+extra;y=directions(data)
    acted=sum(k['matched_both_actuated'] for k in data)
    discord=sum(m['discordant'] for m in y)
    largest=max(y,key=lambda k:abs(k['sum'])); theta=[0.,0.]
    if stage=='pilot':
        advance=acted>=8 and discord>=3 and abs(largest['sum'])>=2
    else:
        advance=acted>=16 and discord>=6 and largest['concordant']>=3 and largest['sign_stable_to_omitting_any_release']
        if advance:
            v=np.array([m['mean'] for m in y]);theta=(.55*p['epsilon']*v/np.linalg.norm(v)).tolist()
    r=dict(protocol=_hash(PLAN),phase=stage,advance=bool(advance),theta=theta,directions=y,paired=data,
           actual_distinct_signed_pairs=acted,regulation_reward_discordance=discord,
           summed_cpu_s=sum(q[k]['compute_cpu_s'] for q in data for k in ('minus','plus')),
           exact_tapes=dict(initial=_hash(ROOT/'initial-signs.json.gz'),**({'extra':_hash(ROOT/'extra-signs.json.gz')} if extra else {})))
    _write(PILOT if stage=='pilot' else BOUNDARY,r)
    print('TT318',stage,'eligible paired directions',y,'actuated whole pairs',acted,'advance',advance,'theta',theta,flush=True)


def report_held(kind='hold'):
    p=checked(); ts={r:_read(ROOT/(f'{kind}-{r}.json.gz')) for r in ('stock','blind','learned')}
    if any(len(d['rows'])!=len(cases(p,kind)) for d in ts.values()):raise ValueError('Not all reserved complete games played')
    rows=[];successful=[];failed=[]
    meters={k:[] for k in ts}
    for a,b,g in zip(*(d['rows'] for d in ts.values()),strict=True):
        roles=list(ts); X=dict(zip(roles,(a,b,g),strict=True));ident=a['shot']['id'];
        q={r:X[r]['tt318'] for r in X}
        same=bool(q['stock']['exact_input']) and len({v['exact_input'] for v in q.values()})==1
        scored={r:bool(v['answered'] and v['low_actual_touch']) for r,v in q.items()};
        newly=same and not scored['stock'] and not scored['blind'] and scored['learned'] and bool(q['learned']['changed_actual_commands'])
        lost=same and q['stock']['paid'] and not (q['learned']['paid'] and (scored['learned'] or not scored['stock']))
        if newly:successful.append(ident)
        if lost:failed.append(ident)
        for r in X:meters[r].append(X[r]['score']['learner'])
        rows.append(dict(id=ident,same_actual_first=same,powered_native_low_score=scored,actual_opening_pay={r:v['paid'] for r,v in q.items()},
                         score={r:[w['score']['learner'],w['score']['opponent']] for r,w in X.items()},
                         law={r:dict(requests=len(w['placements']['requested']),delivered=len(w['placements']['delivered'])) for r,w in X.items()},
                         converted=newly,lost=lost))
    out=RESULT if kind=='hold' else ROOT/'ordinary-results.json'
    _write(out,dict(protocol=_hash(PLAN),held=kind,games=rows,distinct_matched_new_low_powered=successful,former_paid_losses=failed,
                    opens_ordinary=kind=='hold' and len(successful)>=2 and not failed,
                    whole={r:dict(per_start=v,total=sum(v),median=float(np.median(v))) for r,v in meters.items()}))


def witness():
    from .tt29_arm_clearance import ArmClearance
    from .tt29_rally_physics import mujoco
    p=checked(); probe=_read(PILOT); d=_read(ROOT/'initial-signs.json.gz');
    # One independently reproduced exact both-enacted signed contrast. Prefer
    # the first legal discordance and otherwise the first real body intervention.
    q=next((k for k in probe['paired'] if k['difference'] and k['matched_both_actuated']),None)
    if q is None:q=next((k for k in probe['paired'] if k['matched_both_actuated']),None)
    selected=[]; started=process_time()
    if q:
        with (patch.object(OP,'portfolio',bases.teacher.menu),bases.optic.stock.centered(d['ready']),fast.enabled(),
              closing(OP.arena()) as a,closing(OP.arena(detail='cad')) as cad):
            for r in (v for v in d['rows'] if v['shot']['id']==q['id']):
                c=r['placements']['card'];a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed'])
                a.sample_clearance(True);a._cad_reader=(ArmClearance(cad.model,tolerance=0.),mujoco.MjData(cad.model))
                for u in r['actions']:a.exchange(u,np.zeros(5))
                if digest_json(a.events)!=digest_json(r['events']) or digest_json(a.point_placements())!=digest_json(r['placements']):
                    raise ValueError('Independent paired native event or placement mismatch')
                selected.append(dict(sign=r['tt318']['setting']['sign'],event_sha256=digest_json(a.events),
                                     clearance=a.clearance_result(),authority_commands=len(r['tt318']['changed_actual_commands'])))
    _write(ROOT/'native-witness.json',dict(protocol=_hash(PLAN),scope='Short actual rubric drills, not held game validation',
                pair=q,records=selected,verification_cpu_s=process_time()-started))


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','authority','commission','play','report-pilot','report-final','report-held','verify-pilot'))
    a.add_argument('kind',choices=KINDS,nargs='?',default='initial');a.add_argument('role',choices=('signs','stock','blind','learned'),nargs='?',default='signs');q=a.parse_args()
    if q.stage=='seal':seal()
    elif q.stage=='authority':bases.run_authority(checked())
    elif q.stage=='commission':commission(q.kind)
    elif q.stage=='play':active(q.kind,q.role)
    elif q.stage=='report-held':report_held(q.kind)
    elif q.stage=='verify-pilot':witness()
    else:report(q.stage.removeprefix('report-'))
