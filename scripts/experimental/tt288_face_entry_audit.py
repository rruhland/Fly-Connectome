"""Separate attained face entry and actual shot quality on expanded native receipts."""

import argparse
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt273_cell_opponent as rival, tt280_short_low_audit as lows
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import BladeIK, mujoco
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt288_attained_face')
PLAN = ROOT/'audit-plan.json'
REPLAY = ROOT/'observed-paths.json.gz'
TT278 = Path('artifacts/tt278_fresh_cell_transfer')
TT276 = Path('artifacts/tt276_active_cells')
DT = 1./60.
FACE, BALL, HALF = .076, .020, .006
INTERIOR = .061


def native_key(o):
    return digest_json([o['far_contact'],o['near_bounce']])


def lookup(p, ident):
    d=_read(p)
    c=next(x for x in d['cards'] if x['id']==ident)
    return d['ready'],c,d['rows'][d['cards'].index(c)]


def seal():
    m=_read(TT278/'results.json')['exact_same_incoming']['arrivals']
    assigned=[dict(path=str(TT278/('before.json.gz' if x['transition']=='0_to_0' else a+'.json.gz')),
                   release=x['release'],leg=x['leg_'+a],label=x['transition']+'_'+a,
                   native_receipt=x['identity']) for x in m
              if x['transition'] in ('0_to_0','0_to_1')
              for a in (('before',) if x['transition']=='0_to_0' else ('before','after'))]
    for a in ('entry','carried'):
        p=TT276/(a+'.json.gz')
        _,_,r=lookup(p,9550)
        offer=r['placements']['delivered'][1]
        if offer['near_landed'] or offer['near_contact'] is None:
            raise ValueError('The paired expanded-cell touch fault changed')
        assigned.append(dict(path=str(p),release=9550,leg=1,label='cell_touch_fault_'+a,
                             native_receipt=native_key(offer)))
    p=dict(schema='tt288-all-six-plus-conversion-and-touch-control',routes=assigned,
           source_hashes={str(f):_hash(f) for f in (Path(__file__),Path(rival.__file__),TT278/'results.json',
               *map(Path,sorted({x['path'] for x in assigned})))},
           scope='Six regular TT278 incoming receipts unchanged and missed by both banks, each recorded once. '
                 'Include same physical conversion 10969 from both banks and both 9550/1 TT276 exact cell '
                 'touch faults without a point. No change to actions, no new interaction or training. '
                 'Separate the physically attained and publicly observed pose and outcome. Impact geometry '
                 'and closest passage clocks are strictly evaluation. The interior tube uses a stated '
                 '15mm radius reserve plus actual ball radius and racket half thickness. A proxy is not a '
                 'native face contact; wall time, actual quality and emitted reward are separately recorded.')
    if PLAN.exists() and _read(PLAN)!=p:
        raise ValueError('Prior audit assignments changed')
    if not PLAN.exists():
        ROOT.mkdir(parents=True,exist_ok=True)
        _write(PLAN,p)
    return p


def face_proxy(ball, center, normal):
    n=np.asarray(normal)
    n=n if n[1]>=0. else -n
    u=np.asarray(ball)-center
    axial=float(u@n)
    radial=float(np.linalg.norm(u-axial*n))
    return dict(axial_m=axial,radial_m=radial,front_gap_m=axial-BALL-HALF,normal=n.tolist(),delta_xyz=u.tolist())


def closest_game(d, phys, frames, contacts, o, note, events):
    horizon=o['near_contact']['time'] if o['near_contact'] else np.inf
    data=[]
    for row in phys:
        t,p,_,c,n=row[0],row[1:4],row[4:7],row[7:10],row[10:13]
        if not o['near_bounce']['time']-1.e-8<=t<=horizon+1.e-8 or p[2]<.72 or p[1]<-1.92:
            continue
        f=face_proxy(p,c,n)
        legal_gap=lows.gap(np.asarray(p)-c,f['normal'] if isinstance(f['normal'],np.ndarray) else np.asarray(f['normal']))['disk_gap_m']
        data.append(dict(t=t,ball=p,blade=c,**f,disk_gap_m=legal_gap))
    if len(data)<2:
        raise ValueError('Not enough native windows for body/ball separation')
    best=min(data,key=lambda x:x['disk_gap_m'])
    crossing=None
    for a,b in zip(data,data[1:]):
        if a['front_gap_m']>=0.>b['front_gap_m']:
            f=a['front_gap_m']/(a['front_gap_m']-b['front_gap_m'])
            p=np.asarray(a['ball'])+(np.asarray(b['ball'])-a['ball'])*f
            c=np.asarray(a['blade'])+(np.asarray(b['blade'])-a['blade'])*f
            n=np.asarray(a['normal'])+(np.asarray(b['normal'])-a['normal'])*f
            n/=np.linalg.norm(n)
            crossing=dict(t=a['t']+(b['t']-a['t'])*f,ball=p.tolist(),blade=c.tolist(),**face_proxy(p,c,n))
            break
    impact_target=crossing if crossing is not None else best
    interp=[]
    usable={r['tick']:r for r in frames}
    for tick,w in usable.items():
        if tick-2 not in usable or w['pv'] is None or usable[tick-2]['pv'] is None:
            continue
        t=tick*DT; eta=impact_target['t']-t
        if not .065<=eta<=.24 or now_non_inward(w['pv']):
            continue
        p=lows.forecast(np.asarray(w['pv']),eta)
        previous=lows.forecast(np.asarray(usable[tick-2]['pv']),eta+2.*DT)
        interp.append(dict(tick=tick,lead_s=eta,forecast_error_m=float(np.linalg.norm(p-impact_target['ball'])),
                           two_rgb_agreement_m=float(np.linalg.norm(p-previous))))
    early=[x for x in interp if x['two_rgb_agreement_m']<=.018 and x['forecast_error_m']<=.022]
    weighted=None
    weights=np.array([max(0.,x['force_n']) for x in contacts])
    if weights.sum():
        weighted=dict(abs_normal_alignment=float(np.average([abs(x['signed_alignment']) for x in contacts],weights=weights)),
                      radial_m=float(np.average([x['patch_radius_m'] for x in contacts],weights=weights)),
                      normal=np.average([x['outward'] for x in contacts],weights=weights,axis=0).tolist())
    departure=next((x for x in events if x.get('collider')=='learner_racket' and o['near_contact'] is not None
                    and x['time']>=o['near_contact']['time']),None)
    return dict(case=d,flight_sector=o['selected_sector'],paid=o['near_landed'],touch=o['near_contact'] is not None,
                native_stop=events[-1], departure=departure, disk_closest=best,
                front_face_crossing=crossing, interior_shortfall_m=None if crossing is None else max(0.,crossing['radial_m']-INTERIOR),
                first_usable=early[0] if early else None, timing_audit=interp, native_contact=weighted,
                physical=phys,public=frames,faces=contacts,searches=note)


def now_non_inward(x):
    return x[4]>=-1.


def replay(case, ready, card, row):
    offer=row['placements']['delivered'][case['leg']]
    if native_key(offer)!=case['native_receipt']:
        raise ValueError('Exact incoming identity changed')
    far=offer['far_contact']['time']
    until=next((x['far_contact']['time'] for x in row['placements']['delivered'] if x['leg']>offer['leg']),
               row['events'][-1]['time']+.01)
    physical, frames, contacts=[],[],[]
    with lows.stock.centered(ready),closing(rival.arena()) as a:
        cam,rig,stride,lo,hi=lows.stock.resources(a)
        ik=BladeIK(a)
        vision=lows.stock.Vision(rig,a.control_dt,raw=True)
        vision.eye=lows.stock.LearnedOptics(vision.eye,lows.stock.deck.prior.course.OPTIC)
        a.launch(row['shot'],card=card)
        a.partner.reset(seed=card['seed'])
        id_blade,id_ball=a.model.geom('learner_racket').id,a.model.geom('ball').id
        native=a._contacts
        def observe(v):
            native(v)
            now=float(a.data.time)
            if not far<=now<=until:
                return
            c=a.data.geom_xpos[id_blade]
            n=a.data.geom_xmat[id_blade].reshape(3,3)[:,2]
            physical.append([now,*a.ball.tolist(),*a.velocity.tolist(),*c.tolist(),*n.tolist()])
            for j,hit in enumerate(a.data.contact):
                if hit.efc_address<0 or {id_blade,id_ball}!=set(hit.geom):
                    continue
                w=np.zeros(6)
                mujoco.mj_contactForce(a.model,a.data,j,w)
                outward=hit.frame[:3]*(1 if hit.geom[0]==id_blade else -1)
                d=hit.pos-c
                contacts.append(dict(time_s=now,force_n=float(w[0]),signed_alignment=float(outward@n),
                                    patch_radius_m=float(np.linalg.norm(d-(d@n)*n)),outward=outward.tolist()))
        reference=np.asarray(ready).copy()
        prior_q=a.joints.copy()
        with closing(cam),patch.object(a,'_contacts',observe):
            for t,u in enumerate(row['actions']):
                q=a.joints
                if t*DT<=until:
                    x=lows.stock.observed(vision,t,cam.capture() if not t%2 else None,q)
                    if not t%2 and far-.025<=t*DT:
                        c,n=ik.pose(q[:5])
                        frames.append(dict(tick=t,pv=None if x is None else x.tolist(),q=q.tolist(),
                                           dq=((q-prior_q)/DT).tolist(),ref=reference.tolist(),command=u,
                                           blade=c.tolist(),normal=n.tolist()))
                reference=np.clip(reference+np.asarray(u)*stride,lo,hi)
                prior_q=q.copy()
                a.exchange(u,lows.stock.FAR_COMMAND)
        if (digest_json(a.events)!=digest_json(row['events']) or
                digest_json(a.point_placements())!=digest_json(row['placements'])):
            raise ValueError('Recorded native control or opponent phase diverged')
    notes=[v for v in row['searches'] if far<=v['tick']*DT<=min(until,offer['near_bounce']['time']+.52)]
    return closest_game(case,physical,frames,contacts,offer,notes,row['events'])


def run():
    plan=seal()
    done=_read(REPLAY) if REPLAY.exists() else dict(protocol_sha256=_hash(PLAN),cases=[])
    if done['protocol_sha256']!=_hash(PLAN):
        raise ValueError('Cannot resume different physical replay')
    for x in plan['routes'][len(done['cases']):]:
        ready,c,r=lookup(Path(x['path']),x['release'])
        out=replay(x,ready,c,r)
        done['cases'].append(out)
        _write(REPLAY,done)
        closest=out['disk_closest']
        front=out['front_face_crossing']
        print(x['release'],x['leg'],x['label'],out['paid'],out['touch'],
              round(1000*closest['disk_gap_m'],2),None if front is None else round(1000*front['radial_m'],1),
              out['first_usable'] and round(out['first_usable']['lead_s']*1000),out['native_contact'],flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=('seal','run'))
    (seal if a.parse_args().stage=='seal' else run)()
