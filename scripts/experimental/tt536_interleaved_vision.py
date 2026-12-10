"""Preserve stock even camera frames and test genuinely observed odd input."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from time import perf_counter,process_time
from unittest.mock import patch
import numpy as np

from . import tt516_practice_corpus as C
from . import tt516_tilt_trials as T
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt462_streak_witness import native_stats
from .tt_rally_credit import rally_outcomes

ROOT=Path('artifacts/tt536_interleaved_vision')
PLAN=ROOT/'protocol.json';OPTICS=ROOT/'optical-report.json';RESULT=ROOT/'native-report.json'
CAM_PERIOD=1./30;M=T.M;MP=T.MP
CAM_CHECKPOINT=C.NEAR.source.G.COURSE.OPTIC


def sources():
    globs=('tt527_shadow_replication/streak-*-stock.json.gz','tt532_protected_selector/fresh-*-stock.json.gz',
       'tt528_next_receipt/held-*-stock.json.gz','tt503_factored_servo/streak-*-phased.json.gz',
       'tt507_paid_phase_course/transfer/new-*-original.json.gz','tt526_online_return/held-stock.json.gz')
    root=Path('artifacts');seen=set()
    for pattern in globs:
        for f in sorted(root.glob(pattern)):
            raw=_read(f);rows=raw['rows'] if 'rows' in raw else [raw]
            for j,z in enumerate(rows):
                p=z['points'][0];i=p['card']['id']
                if i in seen or not p['offers'] or not 70<len(p['actions'])<=1200:continue
                seen.add(i)
                yield dict(path=str(f),index=j,source_aggregate='rows'in raw,id=i,width=p['card']['exposure'],
                    old_opening_paid=bool(p['counted_times']),raw_rgb_archived='rgb_sha256'in p and 'record'in p)

def original(c):
    r=_read(Path(c['path']))
    p=(r['rows'][c['index']] if c['source_aggregate'] else r)['points'][0]
    if p['card']['id']!=c['id']:raise ValueError('Archive assignment changed')
    return p

def seal():
    paths=(Path(__file__),Path(MP.__file__),Path(C.__file__),C.servo.phase.PLAN,
        C.servo.phase.WEIGHTS,C.NEAR.source.PLAN,Path(C.NEAR.local.partner.__file__),Path(C.speed.__file__),
        CAM_CHECKPOINT)
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('Changed vision, plant or archived control')
        return p
    B=list(sources());opt=[];live=[]
    for width in ('compact','lateral'):
        for paid in (False,True):
            Z=sorted((r for r in B if r['width']==width and r['old_opening_paid']==paid),
                key=lambda r:(not r['raw_rgb_archived'],digest_json([536311,'optics',r['id']])))
            if len(Z)<4:raise ValueError('Lacks distinct early physical paid/fault controls')
            opt.extend(Z[:2]);Y=sorted(Z[2:],key=lambda r:digest_json([536311,'pilot',r['id']]))
            live.extend(Y[:2])
    p=dict(schema='tt536-true-odd-stereo-direct-control',optical_audit=opt,live_pilot=live,
        pins={str(f):_hash(f) for f in (*paths,*(Path(q['path']) for q in [*opt,*live]))},
        mechanism='Two separate original 30-Hz RGB tracks with genuine real timestamp parity. Joint control remains 60 Hz. Even frames and stock optics never read odd state. At odd ticks use only an accepted estimate synchronized to the actual just observed odd frame and not randomly >.12m from the established same-time even propagation; otherwise use exact original input. Same public estimate interface and original motor weights.',
        optical_gate='All original events/placements and available archive RGB/public rows match, including replay under added odd renders. On common actual incoming near-side odd clocks (native y -1.64 to -.50, vy<-1.10), need >=80 paired packets, >=20 substituted packets in >=4 distinct source points, mean Euclidean position reduces >=.5 mm, velocity Euclidean error may not increase >.05 m/s, and 90th percentile position may not worsen >1mm. Native truth used only by offline diagnostic grading, never optical update.',
        experiment='Preassigned held-apart pilot slots are archival development, spanning two compact and two wide paid starts and two compact/two wide early misses. Only if optical gate clears, run both complete first points from the same ordinary launches using unchanged TT503 and TT478. Native continued win after a point is not in this small sensor pilot. No new full benchmark claim or per-receive parameter tuning.')
    ROOT.mkdir(exist_ok=True);_write(PLAN,p);return p

class Interleaved:
    """Odd-phase estimator sees only actual odd exposures at its trained 30 Hz."""
    def __init__(self,rig,dt,dense):
        other=deepcopy(rig) if dense else None
        self.base=MP.Vision(rig,dt,raw=True);self.base.eye=MP.LearnedOptics(self.base.eye,CAM_CHECKPOINT)
        self.odd=MP.Vision(other,dt,raw=True) if other is not None else None
        if self.odd is not None:self.odd.eye=MP.LearnedOptics(self.odd.eye,CAM_CHECKPOINT)
        self.dense=dense;self.dt=dt;self.count=Counter();self.latencies={0:[],1:[]}
        self.K=sha256();self.K_odd=sha256()
        for a in (self.base,self.odd):
            if a and abs(a.eye.filter.period-CAM_PERIOD)>1.e-8:raise ValueError('Checkpoint period not equal to each actual parity period')
        if abs(dt*2-CAM_PERIOD)>1.e-8:raise ValueError('Incorrect physical clock for interleaving')

    def step(self,t,cam,q):
        parity=t%2;frame=None;start_cpu=process_time();start_wall=perf_counter()
        if not parity or self.dense:
            frame=cam.capture()
            self.count[f'rendered_{parity}']+=1
        base=MP.observed(self.base,t,frame if not parity else None,q)
        extra=None;used=False;latest=self.base.eye.latest
        ts=t*self.dt
        base_age=None if latest is None else ts-latest.time
        alt_age=None
        if parity and self.odd is not None:
            extra=MP.observed(self.odd,t,frame,q)
            latest=self.odd.eye.latest
            alt_age=None if latest is None else ts-latest.time
            if extra is not None and alt_age is not None and abs(alt_age)<1.e-8:
                used=base is None or np.linalg.norm(extra[:3]-base[:3])<=.12
                if used:self.count['odd_replaced']+=1
            if not used:self.count['odd_fallback']+=1
        self.latencies[parity].append([process_time()-start_cpu,perf_counter()-start_wall])
        if frame is not None:
            stain=self.K_odd if parity else self.K
            for eye in ('left','right'):stain.update(frame[eye].tobytes())
        return base,extra if used else base,used,base_age,alt_age

def filename(stage,role,i):return ROOT/f'{stage}-{i:02d}-{role}.json.gz'

def equal_archive(p,cmd,events,pl,visual,hash_rgb):
    if any(digest_json(a)!=digest_json(p[k]) for a,k in
           ((cmd,'actions'),(events,'events'),(pl,'placements'))):
        raise ValueError(f"Original direct signed controls/events/placements changed: {p['card']['id']}")
    if 'rgb_sha256' in p:
        r=p['record']['public_demonstration']
        if hash_rgb!=p['rgb_sha256'] or visual!=[z['x'] for z in r]:
            raise ValueError('Original even images or even-propagated stock observations changed')
        return True
    return False

def execute(c,stage,role):
    p=original(c);a,res=M.WORLD[0];cam,rig,stride,lo,hi=res
    a.launch(p['shot'],card=p['card']);a.partner.reset(seed=p['card']['seed'])
    on=role=='dense';sense=Interleaved(rig,a.control_dt,on)
    ref=np.asarray(_read(C.NEAR.source.PLAN)['ready']).copy()
    driver=C.servo.phase.Player('phased')
    base_driver=C.servo.phase.Player('phased') if stage=='audit' else None
    limit=len(p['actions']) if stage=='audit' else a.max_steps
    trace=[];commands=[];visual=[];at=process_time();wall=perf_counter()
    with patch.object(M.C.core,'draw',C.plan.DRAW),C.NEAR.local.partner.enabled([]):
        for t in range(limit):
            q=a.joints.copy()
            base,x,used,age,altage=sense.step(t,cam,q)
            if stage=='audit':
                old=base_driver.command(base,q,ref,stride,lo,hi)
                u=np.asarray(p['actions'][t])
                if not np.array_equal(old,u):raise ValueError(f"Stock command changes on physical replay {c['id']} at {t}")
                proposed=driver.command(x,q,ref,stride,lo,hi)
                # Ground truth is logged after both public estimators/actors have
                # returned, and never passed back to either estimate or motor.
                truth=np.r_[a.ball.copy(),a.velocity.copy()]
                trace.append(dict(t=t,native_evaluation_only=truth,base=base,used=x,odd_used=used,
                    stock_sample_age=age,odd_sample_age=altage,max_candidate_delta=float(np.max(abs(old-proposed)))))
            else:u=driver.command(x,q,ref,stride,lo,hi)
            commands.append(u.tolist());visual.append(None if base is None else base.tolist())
            _,_,done,capped,_=a.exchange(u,MP.FAR_COMMAND)
            ref=np.clip(ref+stride*u,lo,hi)
            if done or capped:break
    events=list(a.events);pl=a.point_placements()
    if any(v['target']!=list(C.plan.DRAW(p['card'],v['leg'])) for v in pl['requested']):
        raise ValueError('Unchanged reactive opponent published other requests')
    for q in trace:
        t=q['t'];near=[e for e in events if e['kind']=='bounce' and e['side']==1 and e['time']<=t/60.+1.e-9]
        q['native_post_bounce_20ms']=bool(near and t/60.-near[-1]['time']<=.025)
    digest=sense.K.hexdigest();raw_equal=False
    if stage=='audit' or not on:raw_equal=equal_archive(p,commands,events,pl,visual,digest)
    if stage=='audit' and sense.count['rendered_1']<=0:raise ValueError('No actual interleaving')
    r=dict(id=c['id'],old_flag=c['old_opening_paid'],width=c['width'],role=role,stage=stage,
           card=p['card'],shot=p['shot'],actions=commands,events=events,placements=pl,public_base=visual,optical_rows=trace,
           captures=dict(sense.count),camera_and_readout_cpu_wall_samples=sense.latencies,archived_even_rgb_digest=digest,
           even_raw_public_archive_equal=raw_equal,odd_rgb_digest=sense.K_odd.hexdigest(),
           verified_fixed_even_and_disabled_physical=(stage=='audit' or not on),cpu_s=process_time()-at,wall_s=perf_counter()-wall,
           physical_s=float(a.data.time),referee=native_stats(events))
    return C.servo.util.normalize(r)

def measure(R):
    def near(z):
        n=z['native_evaluation_only']
        return -1.64<n[1]<-.50 and n[4]<-1.10 and n[2]>.74
    sections={'all_actual_inbound_odd':lambda z:near(z) and z['t']%2,
      'changed_actual_inbound_odd':lambda z:near(z) and z['t']%2 and z['odd_used'],
      'base_absent_actual_inbound_odd':lambda z:near(z) and z['t']%2 and z['base'] is None,
      'actual_inbound_odd_25ms_post_bounce':lambda z:near(z) and z['t']%2 and z['native_post_bounce_20ms'],
      'actual_inbound_even':lambda z:near(z) and not z['t']%2}
    out={}
    for label,mask in sections.items():
        Z=[(a['id'],z) for a in R for z in a['optical_rows'] if mask(z)]
        S=[(i,z)for i,z in Z if z['base'] is not None and z['used'] is not None]
        measures={}
        for mode in ('base','used'):
            P=[np.asarray(z[mode])-z['native_evaluation_only'] for _,z in S]
            if not P:continue
            E=np.asarray(P);d=np.linalg.norm(E[:,:3],axis=1)*1000.;v=np.linalg.norm(E[:,3:],axis=1)
            measures[mode]=dict(position_mean_mm=d.mean(),position_p90_mm=np.quantile(d,.9),
              velocity_mean_mps=v.mean(),velocity_p90_mps=np.quantile(v,.9),
              velocity_over_half_mps=int((v>.50).sum()))
        out[label]=dict(total_actual_clocks=len(Z),paired_valid=len(S),paired_sources=len({i for i,_ in S}),
           changed_packets=sum(z['odd_used'] for _,z in Z),changed_sources=len({i for i,z in Z if z['odd_used']}),
           both_missing=sum(z['base'] is None and z['used'] is None for _,z in Z),
           extra_covers_when_original_absent=sum(z['base'] is None and z['used'] is not None for _,z in Z),
           different_issued_candidate=sum(z['max_candidate_delta']>=.02 for _,z in Z),metrics=measures)
    Q=out['all_actual_inbound_odd'];before,after=(Q['metrics'].get(u) for u in ('base','used'))
    gate=bool(before and Q['paired_valid']>=80 and Q['changed_packets']>=20 and Q['changed_sources']>=4
         and before['position_mean_mm']-after['position_mean_mm']>=.5
         and after['velocity_mean_mps']-before['velocity_mean_mps']<=.05
         and after['position_p90_mm']-before['position_p90_mm']<=1.)
    cost={}
    for parity in ('0','1'):
        clocks=np.asarray([q for z in R for q in z['camera_and_readout_cpu_wall_samples'][parity]])*1000
        cost[parity]=dict(n=len(clocks),mean_cpu_wall_ms=clocks.mean(axis=0).tolist(),
                        p90_cpu_wall_ms=np.percentile(clocks,90,axis=0).tolist())
    return dict(sections=out,advance=gate,camera_clock_cost=cost,exact_archived_even_rgb_and_public_rows=sum(z['even_raw_public_archive_equal'] for z in R),
        exact_fixed_point_physics=len(R),native_seconds=sum(z['physical_s']for z in R),
        total_cpu_seconds=sum(z['cpu_s'] for z in R))

def compare_live(B,H):
    rows=[]
    for a,b in zip(B,H,strict=True):
        R=[rally_outcomes(r['events'])for r in (a,b)]
        d=dict(id=a['id'],width=a['width'],original_opening_paid=a['old_flag'],
               returns=[z['referee']['near']for z in (a,b)],first_match=None,next_after_opening=None)
        change=next((i for i,(u,v) in enumerate(zip(a['actions'],b['actions'])) if u!=v),None)
        until=np.inf if change is None else change/60.+1.e-9
        E=[e for e in a['events'] if e['time']<=until];F=[e for e in b['events'] if e['time']<=until]
        if E!=F:raise ValueError('Physical trajectory changed before first actual action difference')
        d.update(changed_action_clock=change,exact_before_action_change=True)
        D=[z['placements']['delivered']for z in (a,b)]
        if all(D) and all(p[0]['near_bounce'] for p in D):
            matches=[T.origin.arrival(z['events'],p[0])for z,p in zip((a,b),D)]
            if matches[0]==matches[1]:
                d['first_match']=dict(legal=[r[0]['legal']for r in R],powered=[r[0]['powered']for r in R],
                                     touch=[bool(p[0]['near_contact'])for p in D])
                d['next_after_opening']=[r[1]['legal'] if len(r)>1 else None for r in R]
        rows.append(d)
    return dict(rows=rows,totals=[sum(z['referee']['near']for z in r)for r in (B,H)],
                medians=[float(np.median([z['referee']['near']for z in r])) for r in (B,H)],
                no_feed=[sum(not z['referee']['opening_delivered']for z in r)for r in (B,H)],
                cpu_total=[sum(z['cpu_s']for z in r)for r in (B,H)])

def run(stage,core):
    p=seal()
    if stage=='seal':return
    if stage=='live' and not _read(OPTICS)['advance']:raise ValueError('Optical gate did not earn new control')
    C.worker([core])
    if stage=='audit':
        i,g=next((i,q) for i,q in enumerate(p['optical_audit']) if q['raw_rgb_archived'])
        f=filename('disabled','stock',i)
        if not f.exists():
            d=execute(g,'live','stock')
            if not d['even_raw_public_archive_equal'] or d['captures'].get('rendered_1',0):
                raise ValueError('Disabled mode did not reproduce exact camera/control history')
            _write(f,d)
        proof=_hash(f);R=[]
        for i,c in enumerate(p['optical_audit']):
            f=filename(stage,'dense',i)
            if not f.exists():
                d=execute(c,stage,'dense');_write(f,d)
                print('TT536 fixed tape optical',c['id'],d['captures'],'archived RGB exact',d['even_raw_public_archive_equal'],flush=True)
            R.append(_read(f))
        result=measure(R);result.update(protocol_sha256=_hash(PLAN),disabled_parity_sha256=proof)
        _write(OPTICS,C.servo.util.normalize(result))
        print('TT536 real odd-clock optical gate',result['advance'],result['sections']['all_actual_inbound_odd'],flush=True)
    else:
        roles=[]
        for role in ('stock','dense'):
            D=[]
            for i,c in enumerate(p['live_pilot']):
                f=filename(stage,role,i)
                if not f.exists():
                    z=execute(c,stage,role);_write(f,z);print('TT536 control',role,c['id'],z['referee']['near'],flush=True)
                D.append(_read(f))
            roles.append(D)
        _write(RESULT,dict(protocol_sha256=_hash(PLAN),camera_report_sha256=_hash(OPTICS),**compare_live(*roles)))

if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','audit','live'))
    a.add_argument('--core',type=int,default=4);r=a.parse_args();run(r.stage,r.core)
