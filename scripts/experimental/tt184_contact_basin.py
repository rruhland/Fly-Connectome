"""Paid stock contact-tube source capture and sealed physical pilot."""
import argparse
from collections import deque
from pathlib import Path
from time import process_time

import numpy as np

from . import tt184_contact_basin_archive as atlas
from . import tt42_learning_course as course
from . import tt88_inverse_body as inverse
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt54_training_speedups import enabled
from .tt55_midline_margin import physical_contacts

ROOT=atlas.ROOT
PLAN=ROOT/'protocol.json'
CAPTURE=ROOT/'paid-cues.json.gz'
mpc=course.mpc
PAY=((4805,0),(9660,4),(5463,0),(8761,4),(13815,0),(13831,1))
MISS=((9971,7,-.240),(2707,0,.271))
REDRAW=((12144,2),(12749,1))
REGULAR=((12985,1),(4247,0))
REG_SOURCE=(
    Path('artifacts/tt111_fresh_continuation/live-192.json.gz'),
    Path('artifacts/tt152_single_game_transfer/fresh-after.json.gz'),
)
ARCHIVE=atlas.OUT
DT=1./60.


def closest(pool,rid,leg,hint=None):
    a=[r for r in pool if r['release']==rid and r['leg']==leg]
    if not a:raise ValueError(f'Missing preselected native {rid}/{leg}')
    return min(a,key=lambda r:r['height'] if hint is None else abs(r['x']-hint))


def seal():
    src=_read(ARCHIVE)
    paid=[closest(src['interior'],*k) for k in PAY]
    held=[dict(closest(src['touched_misses'],*k),type='untouched') for k in MISS]
    held.extend(dict(closest(src['interior'],*k),type='redraw',
                   target_delta=[(.018 if i==0 else -.018),.014,.007,.052],
                   prep_sign=[1.,-1.][i]) for i,k in enumerate(REDRAW))
    for (release,leg),p in zip(REGULAR,REG_SOURCE,strict=True):
        d=_read(p)
        j=next(i for i,c in enumerate(d['cards']) if c['id']==release)
        r=d['rows'][j]
        hit=next(u for u in r['placements']['delivered'] if u['leg']==leg)
        if not hit['near_landed']:
            raise ValueError('Protected ordinary case is not paid in its original history')
        held.append(dict(type='routine',source=str(p),game=j,release=release,leg=leg,far_s=hit['far_contact']['time'],
              bounce_s=hit['near_bounce']['time'],contact_s=hit['near_contact']['time']))
    ids=[z['release'] for z in [*paid,*held]]
    if len(ids)!=len(set(ids)):
        raise ValueError('Donor and test releases must be mutually disjoint')
    sources={Path(z['source']) for z in [*paid,*held]}|{ARCHIVE,course.OPTIC,inverse.MODEL}
    p=dict(schema='tt184-stock-paid-contact-basin-v1',sources={str(f):_hash(f) for f in sorted(sources)},
           donors=paid,held=held,pass_rule='At least one independent untouched and one altered-goal plus altered-body '
                'release must actually newly pay and receive a genuine unchanged native partner answer relative to both '
                'ordinary and locked-program controls. Preserve routine scores. All matched incoming native impacts/bounces '
                'and geometry must verify. No relaunch or parameter retune after assessment. Stop if no dual-domain result.',
           architecture='Three parts share the same source headers: standard live optical/encoder joint receiver; one-time '
               'phase-aligned paid contact-tube program frozen after its first computed command; same initial program but '
               'repeatably corrected from measured own q/qdot/issued references and updated public RGB through impact. '
               'The actor never sees recipe, known offer, opponent target, release or native phase.',
           acquired_change='Two independently assigned single-leg target perturbations stay inside original TT37 '
               'request ranges, leaving other targets unchanged. The same actual legal powered opponent must issue the new '
               'incoming ball across the arms. A shared earlier bounded direct-joint prep makes body differ in measured '
               'position and velocity relative to its neutral counterfactual. No injected ball, motor power, mount, '
               'pose teleport or private future label in a receiving policy.',
           capture='Reissue unchanged stock natural paid paths. Learn only from public current ball estimates, own encoder '
                'pose and history and issued references. The retrospectively observed/replayed impact and legal answer '
                'are assessment and labeling evidence only. Verify signed contact and actual radius on physical replay.')
    if PLAN.exists() and _read(PLAN)!=p:
        raise ValueError('Frozen pilot changed')
    if not PLAN.exists():_write(PLAN,p)
    return p


def case_read(z):
    d=_read(Path(z['source']))
    return d['ready'],d['cards'][z['game']],d['rows'][z['game']]


def target_offer(r,leg):
    return next(u for u in r['placements']['delivered'] if u['leg']==leg)


def observe(eye,t,cam,a,hist):
    q=a.joints.copy()
    rgb=cam.capture() if t%2==0 else None
    x=mpc.observed(eye,t,rgb,q)
    dq=(q-hist[0])/(len(hist)*DT) if len(hist) else q*0
    hist.append(q)
    return x,q,dq


def sources_run():
    p=seal()
    got=_read(CAPTURE) if CAPTURE.exists() else dict(protocol=_hash(PLAN),rows=[],cpu_s=0.)
    if got['protocol']!=_hash(PLAN):raise ValueError('Archive capture changed')
    try:
        prior=_read(Path(p['donors'][0]['source']))['ready']
        clock,old=process_time(),got['cpu_s']
        with enabled(),mpc.centered(prior):
            a=mpc.arena()
            wide,rig,*_=mpc.resources(a)
            try:
                ik=inverse.tt72.FullPose(a)
                for s in p['donors'][len(got['rows']):]:
                    _,c,r=case_read(s);leg=s['leg'];ink=target_offer(r,leg)
                    tic=ink['near_contact']['time']/DT
                    a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed'])
                    eye=mpc.Vision(rig,a.control_dt,raw=True)
                    eye.eye=mpc.LearnedOptics(eye.eye,course.OPTIC)
                    hist=deque(maxlen=2);notes=[];hits=[]
                    with physical_contacts(a,hits):
                        for t,u in enumerate(r['actions']):
                            x,q,dq=observe(eye,t,wide,a,hist)
                            if tic-26<=t<=tic+8:
                                pos,R,J,W=ik.frame(q[:5],True)
                                notes.append(dict(t=t,x=None if x is None else x.tolist(),
                                    q=q.tolist(),velocity=dq.tolist(),normal=R[:,2].tolist(),center=pos.tolist(),
                                    angular=(W@dq[:5]).tolist(),linear=(J@dq[:5]).tolist(),
                                    ref=a.data.ctrl[a._arm_ids[1][2]].tolist(),u=u))
                            _,_,done,cap,_=a.exchange(u,mpc.FAR_COMMAND)
                            if done or cap or a.rival_returns>=leg+2:
                                break
                    archived=[e for e in r['events'] if e['time']<=a.data.time+1.e-8]
                    if digest_json(archived)!=digest_json(a.events):
                        raise ValueError('Physical donor event tape changed')
                    placement=a.point_placements()['delivered']
                    paid=placement[leg]['near_landed']
                    answered=len(placement)>leg+1 and placement[leg+1]['near_bounce'] is not None
                    if not paid or not answered:raise ValueError('Observed donor failed physically')
                    h=next(v for v in hits if abs(v['time_s']-ink['near_contact']['time'])<1.e-8 and v['side']==1)
                    if h['radial_m']>.058+1.e-8 or abs(h['face_alignment'])<.75:
                        raise ValueError('Conservative archive body center did not certify a face contact')
                    got['rows'].append(dict(spec=s,rows=notes,cad_contact=h,delivered=placement[leg],
                                actual_far_answer=placement[leg+1]['near_bounce'],replayed=t+1,
                                referee=digest_json(archived)))
                    got.update(cpu_s=old+process_time()-clock,complete=len(got['rows'])==len(p['donors']))
                    _write(CAPTURE,got)
                    print(s['release'],s['leg'],round(1000*h['radial_m'],1),round(h['face_alignment'],2),
                         'retained public cue ticks',len([n for n in notes if n['x']]),flush=True)
            finally:a.close()
    finally:
        pass


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=('seal','capture'))
    {'seal':seal,'capture':sources_run}[a.parse_args().stage]()
