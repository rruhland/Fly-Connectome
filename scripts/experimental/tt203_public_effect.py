"""Qualify a camera-only velocity-change teaching signal from actual scoped trials."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time

import numpy as np
from . import tt199_joint_feedback as parent
from . import tt199_native_search as native
from .tt169_contact_finish import public_impulse
from .tt29_fast_camera import native_ball_pixels
from .tt35_error import triangulate
from .tt37_opponent import draw
from .tt54_training_speedups import enabled
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ROOT=Path('artifacts/tt203_public_effect')
PLAN=ROOT/'protocol.json';OUT=ROOT/'public-calibration.json.gz'
DONORS=Path('artifacts/tt40-contact-effect/paired-camera.json.gz')
MP=parent.MP
NAMES=('left','right'); VEL_SCALE=np.array([1.6,4.7,2.9]); G=np.array([0.,0.,-9.81])
TAGS=('zero','p0','m0','p1','m1','p2','m2')


def seal():
    h=_read(native.OUT);p=parent.checked();roster=[]
    if any(len(r['arms'])!=7 for r in h['practice']):raise ValueError('Need all fixed same-incoming antithetic probes')
    for r in h['practice']:
        roster.append(dict(release=r['case']['id'],tags=TAGS,role=r['case']['role']))
    sources=(native.OUT,parent.SOURCE,parent.PLAN,DONORS,Path(__file__),Path('scripts/experimental/tt169_contact_finish.py'))
    spec=dict(schema='tt203-public-object-effect-1',sources={str(p):_hash(p) for p in sources},calibration=roster,
       scope='Only real camera and encoder observations define a training effect. Stock ordinary actor remains 30Hz at assessment. In practice, supplement tested reachable receives with bounded60Hz wide RGB starting at a raw stereo-sensed inward y<-0.73m. The fit uses its own optical timestamps and known own body geometry. True native kinematics only grade sensor error and matched-real gain afterward. No contact, score or release seed can align the camera window. Legacy paid lessons have release-disjoint sensor measurements and are used solely as outcomes, not paths.',
       observed_gate='Require at least 8 actual contact branches with observed public kinks, median outgoing three-axis error <=.40m/s, at least three supported paired signed contrasts of which 2/3 agree with independently graded native motion, and at least one supported left-low 15035 contrast. Keep invisible effects unknown; a detected continuous through-flight under both branches may provide a no-impulse reference but cannot impersonate a hidden contact. Stop before new practice if receiver is not informative.',
       next='If the observation gate passes, use compact direct residual feedback with stronger fixed exploratory authority on unprotected arrivals, identical action limits and no changes to the ordinary opponent. Preseal real return/answer + observed signed-progress training against equal schedule return-only and permuted-sign progress. Stop curriculum unless an independently preassigned real ordinary physical ball scores and elicits its real answer. Do not adjust sensor calibration from native outcomes used to grade it.')
    if PLAN.exists():raise FileExistsError('Already sealed')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,spec)


def checked():
    d=_read(PLAN)
    if any(_hash(Path(k))!=h for k,h in d['sources'].items()):raise ValueError('Original public qualification data changed')
    return d


def donations(excluded):
    data=_read(DONORS);bank=[]
    for row in data['rows']:
        c=row['card']['id']
        if c in excluded:continue
        for r in row['trials'].values():
            x=r['impact']
            if r['score'] and x and x['outgoing'][1]>1.6 and x['outgoing'][2]>.55:
                bank.append(dict(release=c,p=x['center'],v=x['incoming'],out=x['outgoing']))
    if len({r['release'] for r in bank})<3:raise ValueError('No independent real paid RGB response examples')
    return bank


def target(donors,p,v):
    s=[];k=[]
    for d in donors:
        k.append(np.linalg.norm((v-np.asarray(d['v']))/[1.4,1.45,1.5])+.23*abs(p[2]-d['p'][2])/.1)
        s.append(d['out'])
    take=np.argsort(k)[:7];a=np.asarray(k)[take];w=np.exp(-.5*(a-a.min())**2)
    return (w@np.asarray(s)[take])/w.sum()


def progress(v,u,want):
    need=(want-v)/VEL_SCALE; real=(u-v)/VEL_SCALE
    den=max(.035,float(need@need)); alpha=float((real@need)/den)
    residual=np.linalg.norm(real-alpha*need)/np.sqrt(den)
    return float(np.clip(alpha-.23*residual**2,-.35,1.25))


def by_pv(x,bank):
    if x is None:return None
    p,v,u=(np.asarray(x[k]) for k in ('center','incoming','outgoing'))
    return progress(v,u,target(bank,p,v))


def detect(frames,rig):
    s=[native_ball_pixels(frames[n]) for n in NAMES]
    if any(x is None or x.clipped for x in s):return None
    z=triangulate([x.center for x in s],rig)
    if z is None or not np.isfinite(z).all() or not (.63<z[2]<1.58 and abs(z[0])<.85):return None
    if max(np.linalg.norm(rig.fixed[n].project(z)[:2]-x.center) for n,x in zip(NAMES,s,strict=True))>1.8:return None
    return np.asarray(z)


class Burst:
    """Runs on rendered RGB/timestamp and own encoders only; no game callbacks."""
    def __init__(self,rig,ik):
        self.rig,self.ik=rig,ik;self.path=[];self.poses=[];self.start=None;self.photos=0
    def wants(self,tick):
        return tick%2==0 if self.start is None else tick*MP.DT<=self.start+.51
    def acquire(self,tick,frames,enc):
        time=tick*MP.DT;self.photos+=1;p=detect(frames,self.rig)
        if p is not None:
            self.path.append((time,p.copy()))
            if self.start is None and len(self.path)>=3 and p[1]<-.73:
                t,x=self.path[-3];v=(p-x)/max(1.e-4,time-t)
                if .024<=time-t<=.105 and v[1]<-1.10 and p[2]>.81:self.start=time
        self.poses.append((time,self.ik.pose(np.asarray(enc[:5]))[0]))
    def report(self):
        if self.start is None:return None,None
        rows=[(t,p) for t,p in self.path if self.start-.06<=t<=self.start+.51]
        got=public_impulse(rows,self.poses,self.start)
        if got is not None:return got,'observed deflection'
        # Confident unbroken track through the receiving zone, not a missing photo.
        c=[(t,p) for t,p in rows if -1.84<=p[1]<=-.91]
        if len(c)<9 or c[-1][1][1]>-1.70 or c[-1][0]-c[0][0]<.145:return None,None
        T=np.array([t for t,_ in c]);p=np.array([p for _,p in c]);t=T-T[-3]
        A=np.c_[np.ones(len(t)),t];z=p-.5*t[:,None]**2*G;k=np.linalg.lstsq(A,z,rcond=None)[0]
        error=float(np.sqrt(np.mean(np.sum((z-A@k)**2,axis=1))))
        if error>.009 or k[1,1]>-1.2:return None,None
        return dict(center=k[0].tolist(),incoming=k[1].tolist(),outgoing=k[1].tolist(),
                    time=float(T[-3]),available=float(T[-1]),residual_mm=error*1000,pre_points=len(c),post_points=3),'observed unbroken flight'


def labels(row):
    o=row['placements']['delivered'][0];e=o.get('near_contact')
    if not e:return None
    sep=next((z for z in row['events'] if z.get('collider')=='learner_racket' and z['kind']=='separation' and z['time']>=e['time']),None)
    return None if sep is None else dict(center=e['ball'],incoming=e['incoming'],outgoing=sep['velocity'],time=e['time'])


def capture():
    p=checked(); h=_read(native.OUT);src=_read(parent.SOURCE);out=[];start=process_time()
    banks=donations({r['release'] for r in p['calibration']}|{r['id'] for r in parent.checked()['local_check']})
    with enabled(),MP.centered(src['ready']):
        a=MP.arena();cam,rig,*_=MP.resources(a);ik=MP.BladeIK(a)
        try:
            for r in h['practice']:
                c=r['card']; shot=src['rows'][r['case']['index']]['shot']; arms={}
                for k in TAGS:
                    v=r['arms'][k];a.launch(shot,card=c);a.partner.reset(seed=c['seed']);obs=Burst(rig,ik)
                    for j,u in enumerate(v['actions']):
                        if obs.wants(j):obs.acquire(j,cam.capture(),a.joints)
                        a.exchange(u,MP.FAR_COMMAND)
                    if digest_json(a.events)!=digest_json(v['events']):raise ValueError('Practice-only camera burst perturbed an actual native branch')
                    spy=labels(v);x,q=obs.report();ss=by_pv(x,banks)
                    err=None if spy is None or q!='observed deflection' else float(np.linalg.norm(np.asarray(x['outgoing'])-spy['outgoing']))
                    arms[k]=dict(optical=x,source=q,score=ss,public_stereo=[[t,p.tolist()] for t,p in obs.path],public_begin=obs.start,
                              lens_clocks=obs.photos,actual_contact=v['touch'],native_audit=spy,native_score_audit=by_pv(spy,banks),
                              native_velocity_error_mps=err,paid=v['paid'],answered=v['answered'])
                out.append(dict(release=c['id'],arms=arms));print('TT203 vision',c['id'],[(k,v['source'],None if v['native_velocity_error_mps'] is None else round(v['native_velocity_error_mps'],3),v['score']) for k,v in arms.items()],flush=True)
                _write(OUT,dict(protocol=_hash(PLAN),rows=out,complete=False))
        finally:
            if cam.renderer._gl_context:cam.renderer._gl_context.make_current()
            cam.close();a.close()
    pairs=[];err=[]
    for r in out:
        arm=r['arms'];err += [v['native_velocity_error_mps'] for v in arm.values() if v['native_velocity_error_mps'] is not None]
        for i in range(3):
            a,b=arm[f'p{i}'],arm[f'm{i}']
            if a['source']!='observed deflection' or b['source']!='observed deflection' or a['native_score_audit'] is None or b['native_score_audit'] is None:continue
            native_d=a['native_score_audit']-b['native_score_audit']; sensed=a['score']-b['score']
            if abs(native_d)<.017:continue
            pairs.append(dict(id=r['release'],direction=i,optical_signed=sensed,native_signed=native_d,correct=bool(sensed*native_d>0.)))
    m=float(np.median(err)) if err else None; match=sum(d['correct'] for d in pairs)
    ok=len(err)>=8 and m<=.4 and len(pairs)>=3 and match>=2*len(pairs)/3 and any(r['id']==15035 for r in pairs)
    summary=dict(observed_actual=len(err),median_outgoing_error_mps=m,supported_distinct_pairs=len(pairs),correct=match,pairs=pairs,
                 opens_real_learning=bool(ok))
    _write(OUT,dict(protocol=_hash(PLAN),rows=out,complete=True,summary=summary,donors=banks,cpu_s=process_time()-start))
    print('TT203 optical gate',summary,flush=True)


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__);ap.add_argument('mode',choices=('seal','capture'));globals()[ap.parse_args().mode]()
