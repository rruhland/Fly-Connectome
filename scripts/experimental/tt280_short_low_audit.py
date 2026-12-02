"""Replay every TT275 timing-confirmed short-low arrival to separate sensing and motor misses."""

import argparse
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt246_receiver_audit as stock, tt263_reactive_opponent as opponent
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import BladeIK, DRAG
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt280_short_low')
TT275 = Path('artifacts/tt275_wing_exposure')
PLAN = ROOT / 'audit-protocol.json'
ROLLS = {k: TT275 / f'{k}-full-native.json.gz' for k in ('before', 'after')}
TARGET = 'forward_low'
DT = 1. / 60.


def qualified(path):
    old = _read(path)
    play = Path(old['source'])
    if _hash(play) != old['source_sha256']:
        raise ValueError('Native qualification must source the actual action tape')
    d = _read(play)
    records = []
    for c, r, nr in zip(d['cards'], d['rows'], old['rows'], strict=True):
        assert nr['card'] == c and nr['events_sha256'] == digest_json(r['events'])
        legs = [b for b in nr['replies'] if b.get('actual_sector') == TARGET]
        if legs:
            records.append((c, r, legs))
    return play, d['ready'], records


def seal():
    inputs = [Path(__file__), Path(opponent.__file__), opponent.ATLAS, opponent.ROUTES, stock.deck.prior.course.OPTIC]
    visits = []
    for role, p in ROLLS.items():
        play, _, rows = qualified(p)
        inputs.extend([p, play])
        visits.extend(dict(bank=role, card=c, legs=[x['leg'] for x in legs]) for c, _, legs in rows)
    p = dict(schema='tt280-all-positive-timing-short-low-tt275', inputs={str(f): _hash(f) for f in inputs},
             visits=visits, definition='Actual physical short-low placement from TT275 ordinary complete games '
                 'with the previous independently actuated pose/clock support on its incident path. Every '
                 'confirmed paid, non-contact and touch-fault observation is included. No mounting changes, '
                 'robot search, new policy, or truth injected into the otherwise stock optical tracker. Native '
                 'pose/flight are evaluation-only. The independent certificate does not prove this exact arrival '
                 'could be returned from the instantaneous measured joint state.')
    if PLAN.exists() and _read(PLAN) != p:
        raise ValueError('Archived audit scope changed')
    if not PLAN.exists():
        PLAN.parent.mkdir(parents=True,exist_ok=True)
        _write(PLAN,p)
    return p


def gap(d,n,r=.076,b=.020,h=.006):
    """Signed clearance proxy to a finite disk, with ball radius removed."""
    axial=float(d@n)
    radial=float(np.linalg.norm(d-axial*n))
    distance=float(np.hypot(max(0.,abs(axial)-h),max(0.,radial-r))-b)
    return dict(axial_m=axial,radial_m=radial,disk_gap_m=distance,
                delta_xyz=d.tolist())


def forecast(x, eta):
    """Simple drag forecast for cross-episode readout, not a claimed stock native prediction."""
    h=max(1,int(np.ceil(eta/.005)))
    p,v=x[:3].copy(),x[3:6].copy()
    for _ in range(h):
        acc=np.array([0.,0.,-9.81])-DRAG*np.linalg.norm(v)*v
        p+=eta/h*(v+.5*eta/h*acc)
        v+=eta/h*acc
    return p


def describe(p, plan, trace, native, row):
    bounce=p['near_bounce']['time']
    hit=p['near_contact'] and p['near_contact']['time']
    far=p['far_contact']['time']
    sep=next(f['time'] for f in row['events'] if far<=f['time']<=bounce and f.get('collider')=='rival_racket')
    cert=plan['actual_physical_support']
    cert_t=sep+cert['state'][0]
    end=min(hit or np.inf, cert_t+.19)
    native=[v for v in native if bounce-1e-8 <= v[0] <= end+1e-8]
    y=np.asarray(native)
    actual=[]
    for v in y:
        x,center,normal=v[1:4],v[7:10],v[10:13]
        actual.append(dict(time_s=v[0],ball=x.tolist(),blade=center.tolist(),normal=normal.tolist(),
                           **gap(x-center,normal)))
    closest=min(actual,key=lambda x:x['disk_gap_m'])
    wc=min(actual,key=lambda x:abs(x['time_s']-cert_t))
    trace=[v for v in trace if far-.025<=v['tick']*DT<=end+1e-8]
    search=[s for s in row['searches'] if far<=s['tick']*DT<=end]
    early=[s for s in search if s['tick']*DT<=cert_t]
    ref_errors=[]
    for r in trace:
        v=r['optical']
        now=r['tick']*DT
        r['since_bounce_s']=now-bounce
        if v is None or not bounce<=now<=y[-1,0] or v[4]>-.9:
            continue
        truth=np.array([np.interp(now,y[:,0],y[:,i]) for i in range(1,7)])
        e=np.asarray(v)-truth
        dt=cert_t-now
        result=dict(tick=r['tick'],to_certificate_s=dt,instantaneous_position_m=e[:3].tolist(),
                    instantaneous_velocity_mps=e[3:6].tolist())
        if 0.<dt<=.22:
            pred=forecast(np.asarray(v),dt)
            result['forecast_at_certificate_m']=(pred-cert['state'][1:4]).tolist()
        ref_errors.append(result)
    start=min(trace,key=lambda v:abs(v['tick']*DT-bounce))
    clipped_witness_contact=None if hit is None else min(actual,key=lambda v:abs(v['time_s']-hit))
    return dict(leg=p['leg'],far_contact_s=far,bounce_s=bounce,certificate_s=cert_t,
                receipt=digest_json([p['far_contact'],p['near_bounce']]),paid=p['near_landed'],
                touched=bool(hit),actual_touch_s=hit,bounce_xyz=p['near_bounce']['location'],
                same_flight_motion_certificate=cert, stock_pose_at_bounce=start,
                stock_disk_at_certificate=wc,closest_actual_stock_disk=closest,
                hit_geometry=clipped_witness_contact,prior_searches=early,searches_through_end=search,
                optical_native_audit=ref_errors,public=trace,physical=y.tolist(),
                native_events_sha256=digest_json(row['events']))


def capture(a, renderer, rig, stride, lower, upper, ready, card, row, legs):
    a.launch(row['shot'],card=card)
    a.partner.reset(seed=card['seed'])
    eye=stock.Vision(rig,a.control_dt,raw=True)
    eye.eye=stock.LearnedOptics(eye.eye,stock.deck.prior.course.OPTIC)
    geom=a.model.geom('learner_racket').id
    ik=BladeIK(a)
    inds=[b['leg'] for b in legs]
    selected=[row['placements']['delivered'][i] for i in inds]
    saved={k:[] for k in inds}
    native=a._contacts
    def micro(incoming):
        was=a._last_hitter==-1 and a._received_bounce
        i=a.rival_returns-1
        native(incoming)
        if not was and a._last_hitter==-1 and a._received_bounce:
            i=a.rival_returns-1
        if i in saved and (was or a._last_hitter==-1 and a._received_bounce):
            center=a.data.geom_xpos[geom]
            normal=a.data.geom_xmat[geom].reshape(3,3)[:,2]
            saved[i].append([float(a.data.time),*a.ball,*a.velocity,*center,*normal])
    last=max((p['near_contact'] or row['events'][-1])['time'] for p in selected)+.04
    trace=[]
    previous_ref=np.asarray(ready).copy()
    previous_q=a.joints.copy()
    with patch.object(a,'_contacts',micro):
        for tick,u in enumerate(row['actions']):
            q=a.joints
            fresh=np.clip(previous_ref+np.array(u)*stride,lower,upper)
            if tick*DT<=last:
                op=stock.observed(eye,tick,renderer.capture() if not tick%2 else None,q)
                if any(p['far_contact']['time']-.055<=tick*DT<=(p['near_contact'] or row['events'][-1])['time']+.03
                       for p in selected):
                    pos,normal=ik.pose(q[:5]); ref_pos,ref_normal=ik.pose(previous_ref[:5])
                    trace.append(dict(tick=tick,optical=op.tolist() if op is not None else None,
                        q=q.tolist(),dq=((q-previous_q)/DT).tolist(),reference=previous_ref.tolist(),
                        next_reference=fresh.tolist(),u=u,blade=pos.tolist(),face=normal.tolist(),
                        reference_blade=ref_pos.tolist(),reference_face=ref_normal.tolist()))
            previous_q,previous_ref=q.copy(),fresh
            a.exchange(u,stock.FAR_COMMAND)
    if digest_json(a.events)!=digest_json(row['events']) or digest_json(a.point_placements())!=digest_json(row['placements']):
        raise ValueError('Original complete reply and commands do not replay exactly')
    return [describe(p,b,trace,saved[p['leg']],row) for p,b in zip(selected,legs,strict=True)]


def run():
    seal()
    for side,p in ROLLS.items():
        src,ready,visits=qualified(p)
        output=ROOT/(side+'-low.json.gz')
        out=_read(output) if output.exists() else dict(role=side,source=str(src),protocol_sha256=_hash(PLAN),rows=[])
        assert out['protocol_sha256']==_hash(PLAN)
        with stock.centered(ready),closing(opponent.arena()) as a:
            renderer,rig,stride,lo,hi=stock.resources(a)
            with closing(renderer):
                for card,row,legs in visits[len(out['rows']):]:
                    actual=capture(a,renderer,rig,stride,lo,hi,ready,card,row,legs)
                    out['rows'].append(dict(card=card,arrivals=actual))
                    _write(output,out)
                    for k in actual:
                        print(side,card['id'],k['leg'],k['paid'],k['touched'],
                              round(1000*k['closest_actual_stock_disk']['disk_gap_m'],1),
                              round(1000*k['stock_disk_at_certificate']['disk_gap_m'],1),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('seal','run'))
    (seal if parser.parse_args().stage=='seal' else run)()
