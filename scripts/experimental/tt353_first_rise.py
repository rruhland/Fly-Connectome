"""Causal first-photo vertical velocity correction after an observed rebound."""
from argparse import ArgumentParser
from collections import defaultdict, deque
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import tt302_original_stereo_replay as stereo, tt342_between_frames as prior
from .tt29_vision import VERTICAL, flight_terms
from .tt37_rebound import fit
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt353_first_rise')
PLAN=ROOT/'protocol.json'
MODEL=ROOT/'material.json'
RESULT=ROOT/'results.json'
DT=1/60.
PHOTO=2*DT
QA_PX=1.0
BARE=('stock','reflected','first_height')
LATE=('stock','first_height_carried','two_photos')


def fit_noise(p,m):
    """Independent material scatter, never selected by held forecasts."""
    hm=[];vm=[];coverage=[]
    for c in p['train']:
        good=[(q,u,v) for q,u,v in prior.samples(_read(prior.source(c))) if abs(q[2]-m['height'])<.012]
        if good:
            hm.append(float(np.median([abs(q[2]-m['height']) for q,_,_ in good])))
            vm.append(float(np.median([abs(v[2]+m['restitution']*u[2]) for _,u,v in good])))
        coverage.append([c['id'],len(good)])
    return dict(**m,sigma_height_m=float(max(.004,1.4826*np.median(hm))),
                sigma_vz_mps=float(max(.18,1.4826*np.median(vm))),noise_coverage=coverage)


def seal():
    p=_read(prior.SPLIT);m=_read(prior.MODEL)
    if m['split']!=_hash(prior.SPLIT) or any(_hash(Path(k))!=v for k,v in m['source_hashes'].items()):
        raise ValueError('Independent learned material sources no longer match')
    if {c['id'] for c in p['train']}&{c['id'] for c in p['held']}:
        raise ValueError('Training/held optical release overlap')
    ROOT.mkdir(exist_ok=True,parents=True)
    doc=dict(schema='tt353-first-height-causal-v1',held=p['held'],train=p['train'],
             pins={str(f):_hash(f) for f in (prior.SPLIT,prior.MODEL,stereo.PLAN,Path(__file__),
                  *[prior.source(c) for c in p['held']],*[stereo.SOURCES[c['source']] for c in p['held']])},
             clocks='Original actor-selected valid 30 Hz stereo exposures. Fit using three previous contiguous '
                    'photos. Wait until a falling inbound arc predicts an elapsed first table rebound and '
                    'the current photo agrees rather than following no-bounce descent. Never use future pixels for gating, '
                    'bounce labels or stock phase for the new detector. Compare only forecasts at their own availability.',
             controller='Keep fresh stock horizontal position/velocity, vertical position, damping and quality. '
                        'First-height alternative changes only vertical speed. Propagate learned plane and material, '
                        'then once update predicted vertical speed from current observed height innovation using '
                        'independent scatter and elapsed time. A simple no-fusion material prior is separate. '
                        'Wait comparator uses two postbounce photos and gravity-corrected finite difference at '
                        'the second exposure only. Carry the first-height fit causally to that same clock.',
             audit='Read every held episode; count untouched and paid, fixed first paid per release, and no-photo or early '
                   'contact-censored phases separately. Grade only on independently later, pre-contact actual stereo. '
                   'Release-weighted primary outcome is 33 ms later absolute vertical position forecast error '
                   'versus unchanged stock at the first fresh clock. Also report 67 ms and synchronized later-clock '
                   'comparators. Native timestamps and outcomes are audit labels added after predictions.',
             gate='First-height estimates must lower first-clock equal-release vertical error by at least 15% '
                  'relative to stock and beat stock on at least five of the eight releases at the first next photo, '
                  'at least 12 independently later measured episodes. Keep the net scorer and all stock physical '
                  'admission checks. Continue to real trials only with that prior evidence, not a handpicked score.')
    if PLAN.exists() and _read(PLAN)!=doc:raise ValueError('Changed TT353 optical comparison')
    if not PLAN.exists():_write(PLAN,doc)
    f=fit_noise(p,m)
    if MODEL.exists() and _read(MODEL)!=f:raise ValueError('Changed learned prior or measurement scatter')
    if not MODEL.exists():_write(MODEL,f)
    return doc,f


def photo(v):
    x=v['point'];r=v['reprojection_px']
    return None if x is None or r is None or r>QA_PX else np.asarray(x,float)


def bounce(before,now,z,m):
    if (z is None or len(before)<3 or abs(z[0])>.83 or not -1.57<z[1]<-.12
            or not m['height']-.004<z[2]<m['height']+.23):return None
    clocks=np.asarray([r[0] for r in before]);p=np.asarray([r[1] for r in before]);origin=clocks[-1]
    t=clocks-origin
    if (np.max(np.abs(np.diff(t)-PHOTO))>1.e-5 or abs(now-origin-PHOTO)>1.e-5
            or np.min(p[:,2])<m['height']-.002 or np.any(np.diff(p[:,2])>-.004) or np.any(np.diff(p[:,1])>-.025)):
        return None
    q,u,a=fit(t,p)
    if u[1]>=-.9 or u[2]>=-.65 or a[2]>=0 or q[2]<m['height']-.003:return None
    if np.max(np.linalg.norm(q+t[:,None]*u+.5*t[:,None]**2*a-p,axis=1))>.008:return None
    disc=u[2]**2-2*a[2]*(q[2]-m['height'])
    if disc<0:return None
    hit=(-u[2]-np.sqrt(disc))/a[2];age=now-origin-hit
    if not -.002<=hit<PHOTO or not .005<=age<=PHOTO+.002:return None
    at=q+hit*u+.5*hit*hit*a
    if np.any(at[:2]<m['low']) or np.any(at[:2]>m['high']):return None
    pre=u+a*hit;free=q+PHOTO*u+.5*PHOTO**2*a
    if (z[2]-free[2]<.017 or pre[2]>-.85):return None
    d=.133*np.clip(np.linalg.norm(pre),2.5,12.)
    A,B=flight_terms(age,d)
    new=pre*np.array([m['lateral_scale'],m['lateral_scale'],-m['restitution']]);
    guess=at+A*new+B*VERTICAL;err=z[2]-guess[2]
    if abs(err)>.042 or np.linalg.norm(z[:2]-guess[:2])>.055:return None
    # One position innovation. Penalize corrections inferred from a very short
    # elapsed time more than the prior uncertainty permits.
    ratio=m['sigma_height_m']/m['sigma_vz_mps']
    dz=A*err/(A*A+ratio*ratio)
    strength=A*A/(A*A+ratio*ratio)
    friction=np.exp(-d*age)
    return dict(bounce_s=float(origin+hit),age_s=float(age),pre_clock_s=float(origin),prior_position=guess.tolist(),
                photo=z.tolist(),innovation_m=float(err),first_photo_fraction=float(strength),
                reflected_vz=float(new[2]*friction+A*VERTICAL[2]),
                first_height_vz=float((new[2]+dz)*friction+A*VERTICAL[2]),damping=float(d))


def two_photos(first,second,dt,damping):
    a,b=flight_terms(dt,damping)
    earlier=(second[2]-first[2]-b*VERTICAL[2])/a
    return float(earlier*np.exp(-damping*dt)+a*VERTICAL[2])


class OneRise:
    """One first-postbounce amendment per optically observed receive."""
    def __init__(self,m):
        self.m=m
        self.before=deque(maxlen=3)
        self.last=None

    def observe(self,now,z,damping=None):
        """Every actual exposure, including invalid photos. No noncausal label."""
        prior_hit=self.last
        made=None;second=None
        if z is not None:
            if prior_hit is not None and abs(now-prior_hit['clock_s']-PHOTO)<1.e-6 and abs(z[1]-prior_hit['photo'][1])<.24 and z[1]<prior_hit['photo'][1]-.02:
                d=damping if damping is not None else prior_hit['damping']
                A,B=flight_terms(PHOTO,prior_hit['damping'])
                second=dict(first_clock_s=prior_hit['clock_s'],bounce_s=prior_hit['bounce_s'],
                            first_height_carried=float(prior_hit['first_height_vz']*np.exp(-prior_hit['damping']*PHOTO)+
                                                       A*VERTICAL[2]),
                            two_photos=two_photos(prior_hit['photo'],z,PHOTO,d))
            if prior_hit is None or now-prior_hit['clock_s']>.35:
                made=bounce(list(self.before),now,z,self.m)
                if made is not None:
                    made['clock_s']=now
                    self.last=made
            if self.before and (now-self.before[-1][0]>PHOTO+1.e-5 or z[1]-self.before[-1][1][1]>.08):
                self.before.clear()
            self.before.append((now,z.copy()))
        else:self.before.clear()
        return made,second


def amended(f,e):
    """Don't change phase/quality/position nor authorize an unavailable stock optical state."""
    if e is None or f is None or abs(f.time-e['clock_s'])>1.e-7 or f.velocity[1]>=-.9:
        return f
    v=f.velocity.copy()
    v[2]=e['first_height_vz']
    return replace(f,velocity=v)


def state_at(archive,i):
    _,x,_,stamp=archive[i]
    if x is None or stamp is None or abs(stamp-i*DT)>1.e-7 or x[4]>=-.9:return None
    # The archive didn't serialize damping. Original odd propagation without
    # another image recovers that parameter for scoring only, not a label or
    # input used by the first-height estimator. Deployment reads f.damping.
    if i+1>=len(archive):return None
    _,odd,_,next_stamp=archive[i+1]
    if odd is None or next_stamp!=stamp or odd[4]>=0:return None
    d=float(max(0.,-np.log(odd[4]/x[4])/DT))
    return np.asarray(x),d


def label_offer(t,dvr,row):
    for v in dvr:
        b=v['near_bounce']['time']
        e=(v['near_contact'] or row['events'][-1])['time']
        if b-1.e-8<=t<min(e,b+.148):
            return v,e
    return None,None


def assess_case(c,m):
    rec=_read(prior.source(c));raw=_read(stereo.SOURCES[c['source']])['rows'][c['i']]
    dvr=raw['placements']['delivered'];stock=rec['public_estimate']
    e=OneRise(m);found=[];forecast=[]
    pics={v['tick']:photo(v) for v in rec['stereo_exposures']}
    searches={s['tick'] for s in raw['searches']}
    for i,z in pics.items():
        read=state_at(stock,i)
        first,second=e.observe(i*DT,z,damping=read[1] if read is not None else None)
        if first is None and second is None:continue
        label,close=label_offer(i*DT,dvr,raw)
        same=(label is not None and abs((first or second)['bounce_s']-label['near_bounce']['time'])<=.020)
        record=dict(id=c['id'],clock=i,stage='first' if first is not None else 'second',
                    native_leg=label['leg'] if same else None,
                    touched=bool(label['near_contact']) if same else None,paid=bool(label['near_landed']) if same else None,
                    scope_first_paid=bool(label['leg']==c['assigned']['fixed_first_paid']) if same else None,
                    stock_available=read is not None,stock_search=i in searches,estimate=first or second)
        if same:record['delay_after_actual_ms']=1000*(i*DT-label['near_bounce']['time'])
        found.append(record)
        if read is None or not same:continue
        x,d=read
        rates={'stock':x[5]}
        rates.update({k:first[k+'_vz'] for k in BARE[1:]} if first else {k:second[k] for k in LATE[1:]})
        for hop in (2,4):
            future=pics.get(i+hop);time=(i+hop)*DT
            if future is None or time>=close-1.e-9 or not -.1>future[1]>-1.85 or future[1]>=z[1]-.02:
                continue
            A,B=flight_terms(hop*DT,d)
            pred={k:float(x[2]+A*v+B*VERTICAL[2]) for k,v in rates.items()}
            err={k:abs(v-future[2]) for k,v in pred.items()}
            forecast.append(dict(**{k:v for k,v in record.items() if k!='estimate'},horizon=hop,
                                 future_measured_stereo=future.tolist(),vertical_estimate=pred,
                                 vertical_error_m=err,start_stock=x.tolist(),stock_damping=d))
    all_offers=[]
    for v in dvr:
        tb=v['near_bounce']['time'];end=(v['near_contact'] or raw['events'][-1])['time']
        times=[k for k,z in pics.items() if (z is not None and tb<=k*DT<min(end,tb+.10))]
        rs=[u for u in found if u['native_leg']==v['leg']]
        fs=[u for u in forecast if u['native_leg']==v['leg'] and u['stage']=='first' and u['horizon']==2]
        all_offers.append(dict(id=c['id'],leg=v['leg'],paid=bool(v['near_landed']),touched=bool(v['near_contact']),
                              fixed_first_paid=bool(v['leg']==c['assigned']['fixed_first_paid']),
                              optical_photos_before_contact=len(times),first_fresh_tick=min(times,default=None),
                              first_detected=next((u['clock'] for u in rs if u['stage']=='first'),None),
                              second_comparator=next((u['clock'] for u in rs if u['stage']=='second'),None),
                              next_photo_graded=bool(fs)))
    return found,forecast,all_offers


def metrics(rows,keys):
    out={};releases=defaultdict(list)
    for r in rows:releases[r['id']].append(r['vertical_error_m'])
    if not releases:return dict(episodes=0,releases=0)
    per={i:{k:float(np.mean([r[k] for r in x])) for k in keys} for i,x in releases.items()}
    return dict(episodes=len(rows),releases=len(releases),by_release=per,
                equal_release_mae_m={k:float(np.mean([r[k] for r in per.values()])) for k in keys},
                p90_observation_m={k:float(np.quantile([r['vertical_error_m'][k] for r in rows],.9)) for k in keys},
                wins_over_stock={k:sum(r[k]<r['stock'] for r in per.values()) for k in keys if k!='stock'})


def assess():
    p,m=seal();detections=[];forecasts=[];offers=[]
    for c in p['held']:
        a,b,d=assess_case(c,m);detections+=a;forecasts+=b;offers+=d
    stats={}
    for stage,keys in [('first',BARE),('second',LATE)]:
        stats[stage]={}
        for h in (2,4):
            rows=[q for q in forecasts if q['stage']==stage and q['horizon']==h]
            stats[stage][str(h)]=dict(all=metrics(rows,keys),untouched=metrics([r for r in rows if not r['touched']],keys),
                fixed_paid=metrics([r for r in rows if r['scope_first_paid']],keys))
    a={(r['id'],r['native_leg'],r['clock']+r['horizon']):r for r in forecasts if r['stage']=='first' and r['horizon']==4}
    b={(r['id'],r['native_leg'],r['clock']+r['horizon']):r for r in forecasts if r['stage']=='second' and r['horizon']==2}
    keys=sorted(a.keys()&b.keys())
    stats['identical_future_photo_first_vs_later']=dict(first=metrics([a[k] for k in keys],BARE),
                                                         second=metrics([b[k] for k in keys],LATE))
    t=stats['first']['2']['all'];v=t.get('equal_release_mae_m',{})
    gate=t['episodes']>=12 and t['wins_over_stock']['first_height']>=5 and v['first_height']<=.85*v['stock']
    d=dict(protocol=_hash(PLAN),material=_hash(MODEL),qualification=bool(gate),summary=stats,offers=offers,
           causal_detections=detections,next_optical_forecasts=forecasts)
    _write(RESULT,d)
    print('TT353 primary',t,'held offers',len(offers),'unmatched',sum(r['native_leg'] is None for r in detections),
          'qualified',gate,flush=True)
    return d


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('seal','assess'))
    {'seal':seal,'assess':assess}[cli.parse_args().stage]()
