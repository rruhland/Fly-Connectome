"""Screen a regulation-marginal, progressively decorrelated receive curriculum."""

import argparse
from bisect import bisect_right
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import expit, ndtr, ndtri

from .tt4_transfer_trial import _hash, _read, _write


ROOT = Path('artifacts/tt225_transition_curriculum')
SOURCES = {
    'short_practice': Path('artifacts/tt189_short_exposure/drills.json.gz'),
    'ordinary_training': Path('artifacts/tt187_continued_ordinary_skill/live-72.json.gz'),
    'new_launches': Path('artifacts/tt200_new_recorded_flights/live.json.gz'),
}
SETTINGS = {'short_practice':123, 'ordinary_training':72, 'new_launches':64}
# Broad physically useful support tolerances. An entire earlier measured release
# is excluded even if it appears several times or in another archive.
INBOUND_SCALE = np.array([.085, .035, .47, .66, .58])
PHASE = 3
FACE_BOUND = .045
GOAL_SCALE = np.array([.19, .045, .045, .30])


def correlated_uniform(last, fresh, rho):
    """Practice-teacher utility, not installed in regulation play.

    If last and fresh are independent U(0,1), the output is U(0,1).
    Chronological association changes, not the prescribed marginals.
    Both roles may start every short episode with a shared unconditional draw.
    """
    if not 0 <= rho < 1:
        raise ValueError('Use finite mixing with an ordinary independent law at zero')
    if rho == 0:
        return np.asarray(fresh).copy()
    l,f=(np.clip(v,1.e-12,1.-1.e-12) for v in (last,fresh))
    return ndtr(rho*ndtri(l)+np.sqrt(1.-rho*rho)*ndtri(f))


def flight(line):
    x,y,z=line['xyz']; vx,vy,vz=line['velocity']
    if vy>=-.35:
        return None
    t=(-1.53-y)/(.98*vy)
    if not 0<=t<.31:
        return None
    return np.array([x+t*vx,z+t*vz-4.905*t*t,vx,vy,vz])


def contact_shape(offer, events, actions):
    h=offer['near_contact']
    if h is None:
        return None
    t=float(h['time']); p=h['location']; r=h['racket']; tick=int(h['step'])-1
    q=actions[max(0,tick-12):tick,:5]
    v=next((e for e in events if e['time']>t and e['kind']=='legal_return' and e.get('side')==1),None)
    n=any(t<e['time']<(v['time'] if v else t+.80) and e['kind']=='net' for e in events)
    s=next((e for e in events if e['time']>t and e['kind']=='separation' and e.get('collider')=='learner_racket'),None)
    return dict(world_x=float(p[0]), xyz=p, when=t, bound=float(np.linalg.norm(np.asarray(p)-r)),net=n,
                motor=None if len(q)!=12 else q.reshape(3,4,5).mean(axis=1).ravel().tolist(),
                landing=None if v is None else v['location'], departure=None if s is None else s['velocity'])


def observations():
    all_rows=[]; files={}; accounts={}
    stance=None
    for source,path in SOURCES.items():
        d=_read(path); files[str(path)]=_hash(path)
        if len(d['rows'])!=SETTINGS[source]:
            raise ValueError('Changed completed collection')
        if stance is None:
            stance=d['ready']
        if d['ready']!=stance:
            raise ValueError('Changed centered preparation')
        counts=Counter()
        for c,r in zip(d['cards'][:len(d['rows'])],d['rows'],strict=True):
            a=r['placements']; counted=[o for o in a['delivered'] if o['near_bounce']]
            if c['opening']!='random' or any(v['draw']!='random' for v in a['requested']):
                raise ValueError('Only already-played centered broad natural goals are supported')
            if len(counted)!=r['score']['opponent'] or sum(o['near_landed'] for o in counted)!=r['score']['learner']:
                raise ValueError('Disagreement with referee actual counts')
            counts['complete_short_starts' if r['score']['learner']<=3 else 'longer_starts']+=1
            counts['scheduled_end']+=bool(r.get('drill',{}).get('deliberate_stop'))
            actions=np.asarray(r['actions']); prev=None
            for j,o in enumerate(a['delivered']):
                if not o['near_bounce'] or j>=PHASE:
                    continue
                f=flight(o['receive_line']) if o['receive_line'] else None
                m=contact_shape(o,r['events'],actions)
                paid=bool(o['near_landed'])
                answered=paid and j+1<len(a['delivered']) and bool(a['delivered'][j+1]['near_bounce'])
                clean=bool(answered and m and m['bound']<=FACE_BOUND and not m['net'])
                goal=np.asarray(o['target'])
                doc=dict(source=source, release=c['id'], stream=c['seed'], leg=j,
                         game_own=r['score']['learner'], drill_stop=bool(r.get('drill',{}).get('deliberate_stop')),
                         paid=paid,answered=answered,clean=clean,
                         ball=None if f is None else f.tolist(),line=o['receive_line'],goal=goal.tolist(),touch=m,prev=prev)
                all_rows.append(doc)
                prev=dict(ball=doc['ball'],goal=goal.tolist(),touch=m,paid=paid) if paid else None
                counts['first_three_offers']+=1; counts['missing_deep_plane']+=f is None
        accounts[source]=dict(counts)
    return all_rows,files,accounts


def lane(b):
    low=b[1]<1.00
    return ('low' if low else 'ordinary')+('-center' if abs(b[0])<.10 else '-wing')


def ladder(rows):
    good=[r for r in rows if r['clean'] and r['ball'] is not None]
    scales=INBOUND_SCALE
    x=np.asarray([r['ball'] for r in good]); ids=np.asarray([r['release'] for r in good]); stats={}
    for r in rows:
        if r['ball'] is None:
            continue
        p=np.asarray(r['ball']); group=lane(p)
        s=stats.setdefault(group,Counter())
        s['offered']+=1;s['paid']+=r['paid'];s['clean']+=r['clean']
        if not r['paid']:
            here=(ids!=r['release']) & (np.linalg.norm((x-p)/scales,axis=1)<1.0)
            releases=len(np.unique(ids[here])); s['miss_with_one_clean_neighbor']+=releases>0
            s['miss_with_three_clean_neighbors']+=releases>=3
    return {k:dict(v) for k,v in sorted(stats.items())}


def contact_bridge(rows):
    """Could low flight pass through independently *achieved* ordinary patches at any depth?"""
    heights=(.98,1.00,1.015,1.03,1.06)
    matrix={}; actual_sources={}
    for r in rows:
        b=r['ball']; m=r['touch']
        if b is None:
            continue
        group=('center' if abs(b[0])<.10 else 'inner-wing' if abs(b[0])<.22 else 'outer-wing')
        bins=matrix.setdefault(group,[Counter() for _ in range(len(heights)+1)])
        s=bins[bisect_right(heights,b[1])]
        s['offers']+=1; s['paid']+=r['paid']; s['made_contact']+=m is not None; s['clean']+=r['clean']
        s['alt_55mm_clean']+=bool(r['answered'] and m and not m['net'] and m['bound']<=.055)
        s['alt_55mm_paid_even_if_cap_hides_reply']+=bool(r['paid'] and m and not m['net'] and m['bound']<=.055)
        if r['clean']:
            actual_sources.setdefault(group,[]).append(m['xyz'])
    clean=[r for r in rows if r['clean'] and -1.69<=r['touch']['xyz'][1]<=-1.13]
    pts=np.asarray([r['touch']['xyz'] for r in clean]); target_ids=np.array([r['release'] for r in clean]); remote={}
    pace={}; routes=[]
    for s in rows:
        b=s['ball']
        if b is None or not lane(b).startswith('low') or s['paid']:
            continue
        p=s['line']['xyz']; v=s['line']['velocity']
        dt=(pts[:,1]-p[1])/(.98*v[1]); geom=np.c_[p[0]+dt*v[0],p[2]+dt*v[2]-4.905*dt**2]
        gap=geom-pts[:,[0,2]]
        scale=np.array([.045,.024]); d=np.linalg.norm(gap/scale,axis=1)
        d[(dt<0.) | (dt>.31) | (target_ids==s['release'])]=np.inf
        il=int(np.argmin(d)); role=lane(b)
        if np.isfinite(d[il]):
            routes.append(dict(id=s['release'],source=s['source'],leg=s['leg'],radius=float(d[il]),
                               cross_at_y=float(pts[il][1]),deep_z=b[1],closest_gap=gap[il].tolist()))
        count=remote.setdefault(role,Counter()); count['misses']+=1; count['transverse_patch_support']+=bool(d[il]<=1.)
        count['multiple_clean_releases']+=len(np.unique(target_ids[d<=1.]))>=2
        count['support_after_excluding_same_source']+=any(d[i]<=1. and clean[i]['source']!=s['source'] for i in range(len(clean)))
        pace_count=pace.setdefault(role,[Counter(),Counter(),Counter()])
        p=pace_count[bisect_right((3.15,3.65),abs(b[3]))]
        p['offers']+=1;p['touches']+=s['touch'] is not None
    return dict(height_edges_m=heights,body_lanes=matrix,clean_center_paid_xyz_summary={k:{'median':np.median(v,axis=0).tolist(),
                       'minimum':np.min(v,axis=0).tolist(),'maximum':np.max(v,axis=0).tolist()} for k,v in actual_sources.items()},
                low_misses_depth_bridge=remote,nearest_low_patches=routes,low_miss_pace_bins=(3.15,3.65),
                low_misses_versus_pace=pace,
                qualification='Compare each low miss in flight to actual net-free answered blade contact patches of independent releases at each patch\'s own y, not a fixed deep plane. Optimistic kinematic upper screen: 45mm x and 24mm z normalized ellipse, no restrictions on available body orientation, speeds, collision paths, or true flight departure. Support is a reason to investigate, never a planned or proven stroke.')


def uncensored_55mm(rows):
    tighter=[{**r,'clean':bool(r['paid'] and r['touch'] and not r['touch']['net'] and r['touch']['bound']<=.055)} for r in rows]
    return dict(coverage=ladder(tighter), geometrical_bridge=contact_bridge(tighter)['low_misses_depth_bridge'],
                caveat='Sensitivity only. Counts true net-free paid strikes within 55mm even when no reply was allowed at a short cap. Does not label unknown replies as successful.')


def pairs(rows):
    return [r for r in rows if r['prev'] is not None and r['ball'] is not None and r['prev']['ball'] is not None]


def alignment(rows):
    # Diff of public coach requests versus actual flight/body displacements.
    x=np.asarray([r['goal'] for r in rows]); old=np.asarray([r['prev']['goal'] for r in rows]); goal=(x-old)/GOAL_SCALE
    f=np.asarray([r['ball'] for r in rows]); p=np.asarray([r['prev']['ball'] for r in rows]); ball=(f-p)/INBOUND_SCALE
    stroke=np.array([r['prev']['touch']['world_x'] for r in rows]); lateral=abs(f[:,0]-stroke)
    strain=np.linalg.norm(goal[:,[0,2,3]],axis=1); true=np.linalg.norm(ball,axis=1)
    lx=np.abs(goal[:,0]); med=np.median(strain); close=strain<=med
    motion=np.full(len(rows),np.nan)
    for i,r in enumerate(rows):
        if not r['clean'] or not r['touch']['motor'] or not r['prev']['touch']['motor']:
            continue
        x1=np.asarray(r['touch']['motor']); x0=np.asarray(r['prev']['touch']['motor'])
        motion[i]=np.sqrt(np.mean((x1-x0)**2))
    def group(m):
        good=m & np.isfinite(motion)
        return dict(n=int(m.sum()),paid=int(sum(rows[i]['paid'] for i in np.flatnonzero(m))),
                    mean_flight_distance=float(np.mean(true[m])),
                    mean_contact_travel_m=float(np.mean(lateral[m])),
                    observed_motor_pairs=int(good.sum()),
                    mean_precontact_rate_rms=None if not good.any() else float(np.mean(motion[good])))
    return dict(n=len(rows),score=sum(r['paid'] for r in rows),
                signed_correlations=dict(next_minus_prev_lateral=float(np.corrcoef(goal[:,0],ball[:,0])[0,1]),
                    next_minus_prev_height=float(np.corrcoef(goal[:,2],ball[:,1])[0,1]),
                    next_minus_prev_speed=float(np.corrcoef(goal[:,3],-ball[:,3])[0,1])),
                requested_radii_median=dict(all=float(med),lateral=float(np.median(lx))),
                near_goal=group(close),far_goal=group(~close),
                near_lateral_goal=group(lx<=np.median(lx)),far_lateral_goal=group(lx>np.median(lx)))


def feats(rows):
    a=np.asarray([r['ball'] for r in rows]); p=np.asarray([r['prev']['ball'] for r in rows]);
    b=(a-np.array([0.,1.04,0.,-3.5,0.]))/INBOUND_SCALE
    g=np.asarray([r['goal'] for r in rows]); h=np.asarray([r['prev']['goal'] for r in rows]); d=(g-h)/GOAL_SCALE
    d2=(a-p)/INBOUND_SCALE
    lateral=np.abs(a[:,0]-np.array([r['prev']['touch']['world_x'] for r in rows]))/.10
    base=np.c_[np.ones(len(a)),b,abs(b[:,0]),np.minimum(0,b[:,1])**2,np.clip(2.-abs(b[:,0]),0.,2.)*np.minimum(0,b[:,1]),
               (g-np.array([0.,-1.28,1.06,3.565]))/GOAL_SCALE,[r['leg'] for r in rows]]
    return base,np.c_[base,abs(d[:,0]),abs(d[:,2]),abs(d[:,3]),abs(d2[:,0]),np.linalg.norm(d2,axis=1),lateral]


def predict(train, test):
    a,b=feats(train); c,d=feats(test)
    y=np.asarray([not r['paid'] for r in train]); truth=np.asarray([not r['paid'] for r in test])
    def calc(x,z):
        v=np.zeros(x.shape[1]); p=np.diag(np.r_[.2,np.full(x.shape[1]-1,5.)])
        for _ in range(24):
            pred=expit(x@v); w=(pred*(1.-pred)).clip(.003)
            step=np.linalg.solve(x.T@(w[:,None]*x)+p, x.T@(y-pred)-p@v)
            v+=step
            if np.max(abs(step))<1.e-7:break
        p=expit(z@v); return float(np.mean((p-truth)**2)),v.tolist()
    before,_=calc(a,c); after,w=calc(b,d)
    return dict(n=len(test),misses=int(truth.sum()),current_ball_brier=before,add_transition_brier=after,
                change=after-before,model_extra_logodds=w[-6:])


def screen():
    rows,files,accounts=observations(); today=pairs(rows)
    parts={}; unique={}
    for src in SOURCES:
        other={r['release'] for r in rows if r['source']==src}; s=[r for r in today if r['source']==src]
        independent=[r for r in today if r['source']!=src and r['release'] not in other]
        rare=[r for r in rows if r['source']==src and r['ball'] and not r['paid'] and lane(r['ball']).startswith('low')]
        parts[src]=dict(coverage=ladder([r for r in rows if r['source']==src]), alignment=alignment(s), model=predict(independent,s))
        unique[src]=dict(low_misses=len(rare),release_count=len(other),replicated_from_other_sources=len({r['release'] for r in today if r['source']!=src and r['release'] in other}))
    d=dict(files=files,counts=accounts,clean_threshold='Actual native return and powered legal next reply, no observed net, |native contact point - blade center| <= 0.045m (conservative radius). No native signals would reach the learned actor.',
           records=len(rows),same_station=True,novel_ladder=ladder(rows),contact_bridge=contact_bridge(rows),relaxed=uncensored_55mm(rows),transitions=parts,release_overlap=unique,
           source_conditioning='First three legal delivered receives only. A capped short drill stops on already paid real reward, not on an unresolved ball; no extra actual replays. All available completed opportunities, even ones with no deep plane, remain in exposure counts. Models trained on other source(s) excluding all test release IDs. They estimate direction of association only, not a causal counterfactual. The referee data and physical traces are never features for a solver policy.',
           normalized_inbound_scale=INBOUND_SCALE.tolist(),normalized_goal_scale=GOAL_SCALE.tolist())
    ROOT.mkdir(exist_ok=True,parents=True)
    _write(ROOT/'screen.json',d)
    print('rows',len(rows),'pairs',len(today),'ladder',d['novel_ladder'])
    for name,p in parts.items():
        print(name,p['alignment'],p['model'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('screen',)); p.parse_args(); screen()
