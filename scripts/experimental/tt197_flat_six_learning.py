"""Full live RGB points on the separately commissioned flat +6 cm table-edge station."""

import argparse
from collections import Counter
from contextlib import contextmanager
import os
from pathlib import Path
from statistics import median
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np

from . import tt127_clamp_continuation as installation
from . import tt187_continued_ordinary_skill as stock
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt37_joint_report import replay_case
from .tt39_opportunity_map import projected_height
from .tt42_feedback_verification import verify_checkpoint, verify_row
from .tt54_training_speedups import enabled
from .tt120_native_continuation import ContinuePlayer

ROOT = Path('artifacts/tt197_flat_six_learning')
PLAN, SURVEY, PARITY, OUT, REPORT, PROOF = (ROOT / name for name in
    ('protocol.json','installation.json','centered-parity.json','mounted.json.gz','comparison.json','native-witnesses.json'))
SOURCE12 = stock.ROOT / 'live-12.json.gz'
SOURCE24 = stock.ROOT / 'live-24.json.gz'
START = stock.START
START_BANK = START.with_suffix('').with_suffix('.npz')
BANK = OUT.with_suffix('').with_suffix('.npz')
LEARNER = stock.campaign.stream.learner
MP = LEARNER.course.mpc
COURSE, SEASON = LEARNER.course, LEARNER.season
FIXTURE = installation.lateral
DX = .06
BLOCK = 12
H_LOW, H_ORDINARY = 1.00, 1.047
SHOW = ('actions','events','placements','score','memory','motor_audit','searches')


def nice_required():
    if os.getpriority(os.PRIO_PROCESS,0) < 5:
        raise RuntimeError('Native mounting work requires process niceness at least 5')


def local_x(x, dx=DX):
    if x is None:
        return None
    y = np.array(x,dtype=float,copy=True)
    y[0] -= dx
    return y


class Registered(ContinuePlayer):
    """World-state engine, prior conventions mapped into the original base coordinates."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        ask, keep = self.priors.priors, self.priors.keep
        self.priors.priors = lambda x,q,ref,limit: ask(local_x(x),q,ref,limit)
        self.priors.keep = lambda tape,tag: keep([(t,local_x(x),q,r,s) for t,x,q,r,s in tape],tag)

    def begin(self):
        super().begin()
        raw = self.motor.predict
        scale = SEASON.fresh.servo.SCALES['local'][0]
        # A rigid translation only affects the current normalized position.
        # In all past differences, the same offset cancels.
        self.motor.predict = lambda vector: raw(local_x(vector,DX/scale))


def freeze(feeds):
    old = _read(stock.PLAN)
    pilot, complete = (_read(p) for p in (SOURCE12,SOURCE24))
    if (pilot['cards'] != old['practice'] or complete['cards'] != pilot['cards']
            or len(pilot['rows'])!=BLOCK or len(complete['rows'])!=2*BLOCK
            or complete['rows'][:BLOCK]!=pilot['rows']):
        raise ValueError('Need original stable 12/24 game receipts')
    if not _read(stock.confirmation.ROOT/'results.json')['improved'] or old['start']!=_hash(START) or old['weights']!=_hash(START_BANK):
        raise ValueError('Not the qualified ordinary 48-game trained bank')
    for k in ('mode','deck','ready','cap','variant','budget','source_sha256','optical_sha256','carry_sha256','previous_practice','plan_sha256'):
        if complete[k]!=pilot[k]:
            raise ValueError(f'Bank or stock assessment shift {k}')
    if (pilot['mode']!='live' or pilot['deck']!='practice' or pilot['variant']!='elastic'
            or pilot['carry_sha256']!=_hash(START) or pilot['source_sha256']!=_hash(MP.BANK)
            or pilot['optical_sha256']!=_hash(COURSE.OPTIC) or pilot['plan_sha256']!=_hash(stock.PLAN)):
        raise ValueError('Incorrect standard actor')
    geom = _read(installation.PREFLIGHT)
    if not geom['complete']:
        raise ValueError('Use the completed original measured ready commissioning')
    center, mounted = (geom['geometry'][str(x)] for x in (0.,DX))
    if center['ready']!=pilot['ready'] or not mounted['support']['safe']:
        raise ValueError('Not the previously commissioned flat station')
    cards = old['practice'][:2*BLOCK]
    used = set(c['id'] for c in cards)
    if (len(used)!=2*BLOCK or used & set(installation.IDS)
            or used & {c['id'] for c in _read(START)['cards'][:len(_read(START)['rows'])]}):
        raise ValueError('Mounted commissioning and paid motor source release IDs must be disjoint from this benchmark')
    for card,r in zip(cards,complete['rows'],strict=True):
        verify_row(card,r)
    files=(stock.PLAN,SOURCE12,SOURCE24,START,START_BANK,installation.PREFLIGHT,installation.TRAIN,installation.PLAN,
         MP.BANK,MP.BANK.with_suffix('.json'),COURSE.PRACTICE,COURSE.OPTIC,SEASON.fresh.RISK,
         stock.confirmation.PLAN,stock.confirmation.ROOT/'results.json',
         Path('scripts/experimental/tt68_clamp_transfer.py'),Path('scripts/experimental/tt63_lateral_clamp.py'),
         Path('scripts/experimental/tt127_clamp_continuation.py'),Path('scripts/experimental/tt187_continued_ordinary_skill.py'),
         Path('scripts/experimental/tt120_native_continuation.py'),Path(__file__).resolve().relative_to(Path.cwd()))
    packet=dict(schema='tt197-supported-flat-six-live',files={str(f):_hash(f) for f in files},feeds=_hash(feeds),
        cards=cards,original_held=[c['id'] for c in old['practice']],ready={'center':center['ready'],'mounted':mounted['ready']},
        dx_m=DX,cap=pilot['cap'],budget=pilot['budget'],candidate_blocks=[BLOCK,2*BLOCK],
        current_stock_digests=[digest_json(r) for r in complete['rows']],
        procedure='Exactly first 12 unchanged TT187 measured openings and broad independent random reply streams from the same actually paid TT180 post48 bank, plus only the next contiguous twelve if the gate passes. Play each full natural point once with the unchanged ordinary TT37 opponent through physical referee or existing 240-return ceiling. Continuous immediate normal earned credit. Only the whole flat clamp and near base move +.06m. Original fixed world cameras and private mount geometry; body-relative x only for carried raw, temporal and fragment keys. No action samples from fixture donors. No motion generation or retuning. Separate centered parity on the complete archived first point before mounted play.',
        promotion='First twelve must preserve every matched ordinary first return and lose at most .03 of the ordinary common-plane paid fraction. Require either two separately released actual low paid-and-answered offers with positive low conversion evidence (a true matched first rescue or at least two additional low paid/answered and +.10 low success rate), or at least two full paired gains of three or more returns finishing at 15 or more, no median loss and no aggregate own-return loss. Require independent exact native/CAD witness for affected matched first outcomes in both arms, all low evidence used for qualification, and longest mounted point. No pass if any measured penetration. Keep the next batch entirely separate from the original centered benchmark.',
        threshold=dict(low=H_LOW,ordinary=H_ORDINARY,ordinary_allowance=.03,long=15),
        cpu='Do not replay the centered course, except one exact same-camera first-point parity and selected physical native tape audits. Run after a current heavy job completes at niceness at least 5.')
    if PLAN.exists() and _read(PLAN)!=packet:
        raise ValueError('Changed sealed mounting schedule')
    _write(PLAN,packet)


def preflight(feeds=None):
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['files'].items()) or feeds is not None and _hash(feeds)!=p['feeds']:
        raise ValueError('Changed sealed physical, learner or launch input')
    return p


@contextmanager
def station(p,body,cameras=True):
    dx=0. if body=='center' else p['dx_m']
    with enabled(cameras=cameras),installation.stage_mount(dx),MP.centered(p['ready'][body]):
        yield


def survey():
    nice_required(); p=preflight(); arrays={}; receipt={}
    keep=('body_pos','body_quat','body_mass','body_inertia','body_ipos','body_iquat','geom_pos','geom_quat','geom_size','geom_type',
          'geom_contype','geom_conaffinity','geom_friction','geom_bodyid','jnt_range','jnt_pos','jnt_axis','dof_damping',
          'actuator_ctrlrange','actuator_forcerange','actuator_gainprm','actuator_biasprm','actuator_trnid',
          'cam_pos','cam_quat','cam_fovy','cam_intrinsic','cam_sensorsize','eq_data')
    for k in ('center','mounted'):
        with station(p,k,cameras=False):
            a=MP.arena(width=64,height=48,detail='cad')
            try:
                m=a.model
                ready=np.asarray(p['ready'][k])
                pos,q=installation.donor.FullPose(a).frame(ready[:5])
                r=FIXTURE.fixture.support_check(a,'stock')
                pose_clear=FIXTURE.fixture.Reach(a,ready,ready).clear(ready[:5])
                if not r['safe'] or not pose_clear:
                    raise ValueError('The supported CAD station or commissioned ready is not safe')
                arrays[k]={name:np.copy(getattr(m,name)) for name in keep}
                arrays[k]['gravity']=m.opt.gravity.copy()
                arrays[k]['time_step']=float(m.opt.timestep)
                arrays[k]['rates']=a._joint_increments.copy()
                receipt[k]=dict(ready=ready.tolist(),ready_center=pos.tolist(),ready_axis=q[:,2].tolist(),support=r,
                    near_base=m.body('learner_base').pos.tolist(),clamp=m.body('tt20_table_end_clamp').pos.tolist(),
                    parts={n:m.body(n).id for n in ('learner_base','tt20_table_end_clamp')},
                    protocol=a.protocol,rate_scale=a.rate_scale,camera_count=m.ncam)
            finally:a.close()
    one,two=arrays.values()
    v=two['body_pos']-one['body_pos']; desired=np.zeros_like(v)
    desired[list(receipt['center']['parts'].values()),0]=p['dx_m']
    changed={k for k in keep if not np.array_equal(one[k],two[k])}
    if (changed!={'body_pos'} or not np.allclose(v,desired,rtol=0,atol=2e-15)
            or any(not np.array_equal(one[k],two[k]) for k in ('gravity','time_step','rates'))):
        raise ValueError(f'Installation moved more than the two root locations: {changed}')
    a,b=(receipt[k]['ready_center'] for k in receipt)
    error=float(np.linalg.norm(np.asarray(b)-a))
    if error>.0025:
        raise ValueError('Previously commissioned geometric ready did not reproduce')
    _write(SURVEY,dict(protocol=_hash(PLAN),bodies=receipt,checked_exact_unchanged=sorted(set(keep)-changed),
        exact_x_translation_only=True,installed_ready_shift_m=error,nominal_plant_gravity=one['gravity'].tolist(),
        time_step=one['time_step'],no_actual_points=True))


@contextmanager
def actor_resources(p,body):
    ready=p['ready'][body]
    with station(p,body):
        a=MP.arena();cam,rig,*lim=MP.resources(a)
        actor=None
        try:
            with np.load(MP.BANK) as bank:raw=MP.DeepField(bank,'local')
            if body!='center':raw=FIXTURE.BodyRelativeRaw(raw,p['dx_m'])
            scorer=SEASON.fresh.shot.Coverage(_read(SEASON.fresh.RISK))
            with patch.object(MP,'Fragments',lambda b,e:COURSE.Carried(b,e,practice=[COURSE.PRACTICE],held=set(p['original_held']))):
                cls=ContinuePlayer if body=='center' else Registered
                actor=cls(MP.BANK,raw,variant='elastic',budget=p['budget'],coverage=scorer)
            # Set the run-time neutral only after building archived stock keys.
            if body!='center':actor.priors.home=np.array(ready)
            for b in (a,actor.engine.twin):
                x0=b.model.body('learner_base').pos
                x1=b.model.body('tt20_table_end_clamp').pos
                ref=_read(SURVEY)['bodies'][body]
                if not(np.array_equal(x0,ref['near_base']) and np.array_equal(x1,ref['clamp'])
                       and np.array_equal(b._arm_home(1)[0],ready)):
                    raise ValueError('Camera-forward twin and powered fixture must be commissioned to the same ready')
            with np.load(START_BANK) as parent:n=int(parent['serial'])
            starter=_read(START)
            COURSE.resume(actor,START_BANK,dict(starter,rows=[None]*(n-len(starter['rows']))+starter['rows']))
            yield a,cam,rig,lim,ready,raw,actor,n
        finally:
            if actor is not None:actor.close()
            if cam.renderer._gl_context is not None:cam.renderer._gl_context.make_current()
            cam.close();a.close()


def game(box,c,shot,p):
    a,cam,rig,lim,ready,raw,actor,_=box
    n=a.launches; t=perf_counter()
    row=MP.play(a,cam,rig,*lim,ready,c,shot,raw,actor,COURSE.OPTIC,'live',p['cap'],20)
    if a.launches != n+1 or row['placements']['card']!=c:
        raise ValueError('Not one actual launch on original assignment')
    verify_row(c,row)
    row['total_play_wall_s']=perf_counter()-t
    row['complete_natural']=row['events'][-1]['kind']=='point'
    return row


def parity(feeds):
    nice_required(); p=preflight(feeds)
    if _read(SURVEY)['protocol']!=_hash(PLAN):raise ValueError('Run CAD setup first')
    old=_read(SOURCE12)['rows'][0]; card=p['cards'][0]
    with actor_resources(p,'center') as box:
        actual=game(box,card,old['shot'],p)
        matched={k:digest_json(actual[k])==digest_json(old[k]) for k in SHOW}
        verify=dict(protocol=_hash(PLAN),source=_hash(SOURCE12),index=0,id=card['id'],matches=matched,
            same_ready=box[4]==p['ready']['center'],initial_serial=box[-1],result_serial=box[-2].serial,
            controls=len(actual['actions']),own=actual['score']['learner'],far=actual['score']['opponent'],
            cpu_s=actual['runtime_cpu_s'],wall_s=actual['total_play_wall_s'],continuation_enabled=box[-2].continuation is not None)
    _write(PARITY,verify)
    if not all(matched.values()):raise ValueError(f'Centered replay changed {matched}')
    print(verify,flush=True)


def opening(a,b):
    pair=[r['placements']['delivered'][0] if r['placements']['delivered'] else None for r in (a,b)]
    if not all(pair):
        return dict(matched=False,same_far=False,same_bounce=False,same_line=False,
            paid=[bool(o and o['near_landed']) for o in pair],height=None)
    x,y=pair
    both=[digest_json(x[k])==digest_json(y[k]) and x[k] is not None for k in ('far_contact','near_bounce','receive_line')]
    fit=projected_height(x['receive_line']) if both[2] else None
    return dict(matched=bool(all(both)),same_far=both[0],same_bounce=both[1],same_line=both[2],height=fit,
                paid=[bool(o['near_landed']) for o in pair],incoming_sha256=[digest_json({k:o[k] for k in ('target','far_contact','near_bounce','receive_line')}) for o in pair])


def stats(cards,rows):
    scores=[r['score']['learner'] for r in rows]; counts=Counter(); lows=[]
    for c,r in zip(cards,rows,strict=True):
        d=r['placements']['delivered']
        for i,o in enumerate(d):
            if not o['near_bounce']:continue
            line=o['receive_line']; counts['actual_legal_offers']+=1
            if line is None:
                counts['no_common_line']+=1
                counts['no_line_paid']+=bool(o['near_landed']); continue
            h=projected_height(line); label='low' if h<H_LOW else 'ordinary' if h>=H_ORDINARY else 'transition'
            cnt=bool(o['near_landed']); answer=bool(cnt and i+1<len(d) and d[i+1]['near_bounce'])
            counts[label+'_offered']+=1;counts[label+'_paid']+=cnt;counts[label+'_paid_answered']+=answer
            counts[label+'_touched']+=o['near_contact'] is not None
            if label=='low' and answer:
                lows.append(dict(id=c['id'],leg=o['leg'],x_at_common_y=line['xyz'][0],projected_h_m=h,
                    contact=o['near_contact'],same_world_plane_y=line['xyz'][1]))
    return dict(own=sum(scores),far=sum(r['score']['opponent'] for r in rows),scores=scores,peak=max(scores),
        median=median(scores),zeros=scores.count(0),at_least_5=sum(s>=5 for s in scores),at_least_15=sum(s>=15 for s in scores),
        sim_seconds=sum(r['events'][-1]['time'] for r in rows),cpu_s=sum(r['runtime_cpu_s'] for r in rows),
        wall_s_if_measured=sum(r['total_play_wall_s'] for r in rows) if all('total_play_wall_s' in r for r in rows) else None,
        control_ticks=sum(len(r['actions']) for r in rows),common_plane_counts=dict(counts),low_paid_and_answered=lows,
        natural=sum(r['events'][-1]['kind']=='point' for r in rows))


def results(p,d,limit=BLOCK):
    n=min(limit,len(d['rows'])); orig=_read(SOURCE24)['rows'][:n]; new=d['rows'][:n];cards=p['cards'][:n]
    frame=[dict(id=c['id'],center=a['score']['learner'],mounted=b['score']['learner'],**opening(a,b))
           for c,a,b in zip(cards,orig,new,strict=True)]
    a,b=(stats(cards,r) for r in (orig,new)); ca,cb=(z['common_plane_counts'] for z in (a,b));
    def fraction(values,key,tail='_paid'):
        return values.get(key+tail,0)/max(1,values.get(key+'_offered',0))
    dm=fraction(cb,'ordinary')-fraction(ca,'ordinary')
    matches=[s for s in frame if s['matched']]
    order_loss=[x['id'] for x in matches if x['height']>=H_ORDINARY and x['paid']==[True,False]]
    rescued=[s['id'] for s in matches if s['height']<H_LOW and s['paid']==[False,True]]
    lows={x['id'] for x in b['low_paid_and_answered']}
    long=[r['id'] for r in frame if r['mounted']>=15 and r['mounted']>=3+r['center']]
    low=(len(lows)>=2 and (bool(lows & set(rescued)) or
         (cb.get('low_paid_answered',0)>=2+ca.get('low_paid_answered',0)
          and fraction(cb,'low','_paid_answered')-fraction(ca,'low','_paid_answered')>=.10)))
    long_ok=len(long)>=2 and b['median']>=a['median'] and b['own']>=a['own']
    return dict(protocol=_hash(PLAN),source_rows=n,center=a,mounted=b,openings=frame,
        same_far=sum(x['same_far'] for x in frame),same_near_bounce=sum(x['same_bounce'] for x in frame),
        same_complete_first=sum(x['matched'] for x in frame),
        same_first_0_to_1=[x['id'] for x in matches if x['paid']==[False,True]],
        same_first_1_to_0=[x['id'] for x in matches if x['paid']==[True,False]],
        ordinary_fraction_change=dm,ordinary_matched_losses=order_loss,passes_ordinary=(dm>=-.03 and not order_loss),
        low_earned_signal=low,low_first_rescues=rescued,long_earned_signal=long_ok,long_gain_cases=long,
        eligible_before_cad=(n==BLOCK and dm>=-.03 and not order_loss and (low or long_ok)))


def report():
    p=preflight();d=_read(OUT)
    out=results(p,d)
    if len(d['rows'])>BLOCK:out['total']=results(p,d,2*BLOCK)
    out['data_sha256']=_hash(OUT)
    if PROOF.exists():out['witness_sha256']=_hash(PROOF)
    _write(REPORT,out)
    print({k:out[k] for k in ('source_rows','same_complete_first','same_first_0_to_1','same_first_1_to_0','passes_ordinary','low_earned_signal','long_earned_signal','eligible_before_cad')},flush=True)


def audit():
    nice_required();p=preflight();d=_read(OUT);base=_read(SOURCE24);n=len(d['rows']);r=results(p,d,n)
    if n not in (BLOCK,2*BLOCK):raise ValueError('A whole predeclared tranche is required')
    selectors={}
    for i,s in enumerate(r['openings']):
        if s['matched'] and s['paid'][0]!=s['paid'][1]:selectors.update({('center',i):'same-arrival-outcome-change',('mounted',i):'same-arrival-outcome-change'})
    def include(which,i,reason):selectors[(which,i)]=selectors.get((which,i),reason)
    # Whole rally witness for the mounted peak, plus any additional project-length instance.
    peak=max(range(n),key=lambda i:d['rows'][i]['score']['learner']);include('mounted',peak,'mounted-best')
    for i,row in enumerate(d['rows']):
        if row['score']['learner']>72:include('mounted',i,'project-scale-mounted-record')
    if r['eligible_before_cad']:
        ids=sorted({o['id'] for o in r['mounted']['low_paid_and_answered']}) if r['low_earned_signal'] else []
        needed=ids[:2] if len(ids)>=2 else r['long_gain_cases'][:2]
        for ident in needed:include('mounted',next(i for i in range(n) if p['cards'][i]['id']==ident),'advancement-witness')
    o=_read(PROOF) if PROOF.exists() else dict(protocol=_hash(PLAN),verified={})
    if o['protocol']!=_hash(PLAN):raise ValueError('Different CAD assignment')
    for (body,i),reason in sorted(selectors.items()):
        key=f'{body}-{i:02d}';c=p['cards'][i];row=(d if body=='mounted' else base)['rows'][i];sha=digest_json(row)
        if key in o['verified']:
            if o['verified'][key]['row_sha256']!=sha:raise ValueError('Previously verified physical tape differs')
            continue
        t=process_time()
        with station(p,body,cameras=False):
            check=replay_case(p['ready'][body],'random',c,row)
        o['verified'][key]=dict(check,body=body,index=i,reason=reason,row_sha256=sha,mount_x_m=DX if body=='mounted' else 0.,cpu_s=process_time()-t)
        _write(PROOF,o)
        print('CAD',key,c['id'],check['own'],check['clearance'],flush=True)
    o['completed_audit_rows']=n;_write(PROOF,o)
    report()


def run(feeds,extend=False):
    nice_required();p=preflight(feeds);cal=_read(SURVEY);pq=_read(PARITY)
    if (cal['protocol']!=_hash(PLAN) or pq['protocol']!=_hash(PLAN) or not all(pq['matches'].values())):
        raise ValueError('Require exact original centered RGB replay before moving the station')
    start= _read(OUT) if OUT.exists() else dict(protocol=_hash(PLAN),cards=p['cards'],ready=p['ready']['mounted'],mount_x_m=DX,
        mount_label='flat right +6 cm with unchanged benchmark opponent, not the centered record',rows=[])
    limit=2*BLOCK if extend else BLOCK
    if start['protocol']!=_hash(PLAN):raise ValueError('Mounted continuation assignment changed')
    if extend:
        r=results(p,start);proof=_read(PROOF)
        if (not r['eligible_before_cad'] or proof['protocol']!=_hash(PLAN) or proof['completed_audit_rows']<BLOCK
                or any(v['clearance']['penetration_samples'] for v in proof['verified'].values())):
            raise ValueError('First mounted tranche failed its protected low/long score gate')
    if len(start['rows'])>=limit:return
    old=_read(SOURCE24)
    with actor_resources(p,'mounted') as box:
        actor,initial=box[-2:]
        if start['rows']:
            COURSE.resume(actor,BANK,dict(start,rows=[None]*initial+start['rows']))
        for j in range(len(start['rows']),limit):
            c=p['cards'][j]
            print('start',j+1,'flat+6cm',c['id'],flush=True)
            row=game(box,c,old['rows'][j]['shot'],p)
            if j and start['rows'][-1]['memory']['after']!=row['memory']['before']:
                raise ValueError('New physical credit did not carry to the next mounted start')
            start['rows'].append(row)
            start['checkpoint_sha256']=COURSE.save(actor,BANK)
            _write(OUT,start)
            print('mounted',j+1,c['id'],row['score']['learner'],row['score']['opponent'],len(row['actions']),
                  'vs centered',old['rows'][j]['score']['learner'],flush=True)
    verify_checkpoint(BANK,[None]*initial+start['rows'],start['checkpoint_sha256'])
    report()


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('seal','survey','parity','run','extend','report','audit'))
    cli.add_argument('--feeds',type=Path,default=Path('/tmp/tt25-rallies.json'))
    a=cli.parse_args()
    if a.stage=='seal':freeze(a.feeds)
    elif a.stage in ('run','extend'):run(a.feeds,a.stage=='extend')
    elif a.stage=='parity':parity(a.feeds)
    else:globals()[a.stage]()
